"""Player velocities: Savitzky-Golay derivatives inside continuous runs of frames.

Two versions of one filter. The centred one is for drawing: it reads the future, which is right for
a picture, since there is no lag and an arrow points where the player is going at that frame. The
causal one evaluates the same filter at the last frame of its window, so it reads only the past;
anything that feeds a model takes it.

A run is a stretch of consecutive frames of one player in one period, and nothing is differentiated
across its ends: substitutions, untracked broadcast frames, half-time and broken tracks all close
one. A broken track shows up as a step faster than MAX_SPEED_MS, the player speed unravelsports
caps its tracking at (`max_player_speed`), far out in the tail of the steps this data holds
(docs/data_specs/measured.md, speeds). The run is cut there so the jump does not smear into the
window around it, and a smoothed speed still past the limit is left NaN rather than capped, since a
capped arrow would still be invented.

The window and order, 11 frames and quadratic, about a second at 10 fps, come from earlier work on
this provider and are kept by a preregistered measure of the velocity that is drawn
(docs/research/checks/smoothing.prereg.md, its report smoothing.txt beside it). Against the body
pose's own movement in the matches that carry it, the measure separates from it no other window
and no Butterworth filter, Kalman smoother, smoothing spline or Whittaker-Henderson smoother
chosen out of match: a shorter window and a Butterworth come closer to the player's velocity on
average by less than their interval, each family is further from it on the hardest
accelerations, and none moves an arrow's tip by its own stroke on one player-frame in
twenty-two. The window is counted in frames, so at another frame rate it spans another time. A
run shorter than the window falls back to np.gradient, and a single frame has no velocity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs, savgol_filter

SG_WINDOW, SG_ORDER = 11, 2
MAX_SPEED_MS = 12.0


def run_starts(frame: np.ndarray, *keys: np.ndarray, cut: np.ndarray | None = None) -> np.ndarray:
    """First row of every run of consecutive frames, for rows sorted by `keys` and then `frame`.

    A run also ends wherever a key changes, and between rows i and i + 1 where `cut[i]` is true.
    """
    new = np.diff(frame) != 1
    for key in keys:
        new |= np.diff(key) != 0
    if cut is not None:
        new |= cut
    return np.flatnonzero(np.r_[True, new])


def velocities(players: pd.DataFrame, fps: float, causal: bool = False) -> pd.DataFrame:
    """vx, vy and vel (the speed, by CDF's name) in m/s for each row of a canonical players table,
    on the same index.

    causal=True leaves a run's first SG_WINDOW - 1 frames NaN, since no full window of the past
    exists there, and has no fallback for runs shorter than the window.
    """
    p = players.sort_values(["player_id", "period", "frame_id"])
    frame, period, pid = (p[c].to_numpy() for c in ("frame_id", "period", "player_id"))
    x, y = p["x"].to_numpy(float), p["y"].to_numpy(float)
    vx, vy = np.full(len(p), np.nan), np.full(len(p), np.nan)
    missing = ~(np.isfinite(x) & np.isfinite(y))
    step = np.hypot(np.diff(x), np.diff(y)) * fps
    starts = run_starts(frame, pid, period,
                        cut=(step > MAX_SPEED_MS) | missing[1:] | missing[:-1])
    past = savgol_coeffs(SG_WINDOW, SG_ORDER, deriv=1, delta=1 / fps, pos=SG_WINDOW - 1, use="dot")
    for i, j in zip(starts, np.r_[starts[1:], len(p)]):
        if causal:
            if j - i >= SG_WINDOW:
                vx[i + SG_WINDOW - 1:j], vy[i + SG_WINDOW - 1:j] = (
                    np.correlate(c[i:j], past, mode="valid") for c in (x, y))
        elif j - i >= SG_WINDOW:
            vx[i:j], vy[i:j] = (savgol_filter(c[i:j], SG_WINDOW, SG_ORDER, deriv=1, delta=1 / fps,
                                              mode="interp") for c in (x, y))
        elif j - i >= 2:
            vx[i:j], vy[i:j] = np.gradient(x[i:j], 1 / fps), np.gradient(y[i:j], 1 / fps)
    vel = np.hypot(vx, vy)
    broken = vel > MAX_SPEED_MS
    vx[broken] = vy[broken] = vel[broken] = np.nan
    return pd.DataFrame({"vx": vx, "vy": vy, "vel": vel}, index=p.index).reindex(players.index)


def with_velocities(players: pd.DataFrame, fps: float) -> pd.DataFrame:
    """A canonical players table with its velocities beside it, as every layer reads them: vx, vy
    and vel, centred for drawing, and the same three with a _causal suffix for models."""
    return players.join(velocities(players, fps)).join(
        velocities(players, fps, causal=True).add_suffix("_causal"))
