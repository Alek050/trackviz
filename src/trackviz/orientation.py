"""Which way a player faces: measured from body pose where it exists, estimated where it does not.

The vision model consumes a head angle. The open data measures it only in the matches with body
pose, so there are two paths and they are never confused:

  from_pose()      head, shoulder and hip angles from the joints. Measured.
  from_velocity()  the direction of travel standing in for all three. Estimated, and blind to a
                   player who stands still or scans without turning.

Both return head_angle, shoulder_angle, hip_angle, shoulder_width and `source` ("pose" or
"velocity") on the caller's index; the vision layer (`trackviz.player_view`) calls a head measured
where the pose resolves it on the frame. What the estimate costs, by speed, is in
docs/data_specs/orientation_error.md, and below MIN_SPEED_MS the direction of travel is barely
better than chance there.

Angles are radians counter-clockwise from +x, in the tracking's frame. Facing is the perpendicular
to the left-to-right joint axis and the head is the vector from the ear midpoint to the nose, read
off the open data's named joints, a method and a smoothing (SMOOTH_WINDOW, SMOOTH_ORDER) carried
from earlier work on pose. Smoothing is centred, which suits drawing and is leakage for a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.signal import savgol_filter

from .kinematics import run_starts, velocities

ANGLES = ("head_angle", "shoulder_angle", "hip_angle")
SMOOTH_WINDOW, SMOOTH_ORDER = 7, 2
MIN_SPEED_MS = 0.5


def facing_from_axis(lx: ArrayLike, ly: ArrayLike, rx: ArrayLike, ry: ArrayLike) -> np.ndarray:
    """Facing from a left-to-right body axis, rotated +90 degrees.

    Looking along +x, the left shoulder sits at +y and the right at -y: the left-to-right vector is
    (0, -1) and its +90-degree rotation is (1, 0). Hence arctan2(dx, -dy).
    """
    return np.arctan2(np.asarray(rx) - np.asarray(lx), -(np.asarray(ry) - np.asarray(ly)))


def head_yaw(nose_x: ArrayLike, nose_y: ArrayLike, lear_x: ArrayLike, lear_y: ArrayLike,
             rear_x: ArrayLike, rear_y: ArrayLike) -> np.ndarray:
    """Head direction in the ground plane, from the midpoint of the ears to the nose."""
    return np.arctan2(np.asarray(nose_y) - (np.asarray(lear_y) + np.asarray(rear_y)) / 2,
                      np.asarray(nose_x) - (np.asarray(lear_x) + np.asarray(rear_x)) / 2)


def wrap(a: ArrayLike) -> np.ndarray:
    """Wrap to [-pi, pi]."""
    return np.arctan2(np.sin(a), np.cos(a))


def angular_error(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Unsigned angular distance in [0, pi], the short way round."""
    return np.abs(wrap(np.asarray(a) - np.asarray(b)))


def smooth_angles(angles: ArrayLike, frame: ArrayLike, player_id: ArrayLike) -> np.ndarray:
    """Centred Savitzky-Golay on sine and cosine, within runs of consecutive frames of one player.

    Sine and cosine keep the series continuous through the wrap at pi. Runs shorter than the window
    and NaNs are left as they are; the result comes back in the input's order.
    """
    order = np.lexsort((frame, player_id))
    a = np.asarray(angles, float)[order]
    bad = ~np.isfinite(a)
    starts = run_starts(np.asarray(frame)[order], np.asarray(player_id)[order],
                        cut=bad[1:] | bad[:-1])
    out = a.copy()
    for i, j in zip(starts, np.r_[starts[1:], len(a)]):
        if j - i >= SMOOTH_WINDOW:
            out[i:j] = np.arctan2(savgol_filter(np.sin(a[i:j]), SMOOTH_WINDOW, SMOOTH_ORDER),
                                  savgol_filter(np.cos(a[i:j]), SMOOTH_WINDOW, SMOOTH_ORDER))
    result = np.empty_like(out)
    result[order] = out
    return result


def from_pose(joints: pd.DataFrame, smooth: bool = True) -> pd.DataFrame:
    """Measured angles on the index of `joints`.

    joints  pose_frame_id, player_id and `<joint>_x`, `<joint>_y` in pitch metres for nose, lEar,
            rEar, lShoulder, rShoulder, lHip and rHip, as `trackviz.pose` streams them.
            `shoulder_width` is the measured shoulder span.
    """
    j = joints
    out = pd.DataFrame({
        "head_angle": head_yaw(j.nose_x, j.nose_y, j.lEar_x, j.lEar_y, j.rEar_x, j.rEar_y),
        "shoulder_angle": facing_from_axis(j.lShoulder_x, j.lShoulder_y,
                                           j.rShoulder_x, j.rShoulder_y),
        "hip_angle": facing_from_axis(j.lHip_x, j.lHip_y, j.rHip_x, j.rHip_y),
        "shoulder_width": np.hypot(j.rShoulder_x - j.lShoulder_x,
                                   j.rShoulder_y - j.lShoulder_y).to_numpy(),
    }, index=joints.index)
    if smooth:
        for col in ANGLES:
            out[col] = smooth_angles(out[col], j.pose_frame_id, j.player_id)
    out["source"] = "pose"
    return out


def from_velocity(players: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Estimated angles on the index of a canonical players table.

    Uses its vx and vy when present, as the cache stores them, and kinematics.velocities otherwise.
    Below MIN_SPEED_MS the angle is held at the player's last usable value within the run of frames,
    and `vel` comes back alongside so the drawing layer can widen the cone as the speed falls.
    """
    v = players if {"vx", "vy"} <= set(players.columns) else velocities(players, fps)
    vel = np.hypot(v["vx"], v["vy"])
    angle = pd.Series(np.arctan2(v["vy"], v["vx"]), index=players.index)
    angle = angle.where(vel >= MIN_SPEED_MS)
    p = players.sort_values(["player_id", "period", "frame_id"])
    run = np.zeros(len(p), dtype=int)
    run[run_starts(p["frame_id"].to_numpy(), p["player_id"].to_numpy(), p["period"].to_numpy())] = 1
    held = angle.loc[p.index].groupby(np.cumsum(run)).ffill().reindex(players.index)
    out = pd.DataFrame({col: held for col in ANGLES}, index=players.index)
    out["shoulder_width"] = np.nan
    out["vel"] = vel
    out["source"] = "velocity"
    return out
