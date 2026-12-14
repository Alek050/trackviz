"""The 3D viewer's ball-at-the-feet check, run on every pass of the matches with body pose.

At a pass the ball should sit within a foot's length of one of the passer's foot joints. The pose
file carries its own ball and its own player positions, and neither is the tracking's, so ball and
body can be put together three ways:

  A  the pose file's ball and joints, as the file has them
  B  the tracking's ball, and the joints moved so the mid-hip sits on the tracked point
  C  the tracking's ball and the joints as the pose file has them, unmoved

A pass is a player possession ending in a pass. For each, the distance on the pitch from the ball
to the nearest of the passer's heel, toe and ankle joints is read on every pose frame within 0.2 s
of the possession's last frame, the tracking read linearly between its frames, and the minimum is
kept. A pass whose passer has no foot joint in that span is left out.

Run: python docs/research/checks/ball_at_the_feet.py
"""
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pajson
from joblib import Parallel, delayed

from trackviz import cache, pose
from trackviz.io import skillcorner as sc

FEET = ("lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe", "lAnkle", "rAnkle")
USED = (*FEET, "midHip")
HALF = 5                                        # pose frames each side: 0.2 s at 25 fps
FOOT_M = 0.3
_XYZ = pa.struct([("xyz", pa.list_(pa.float64()))])
_SCHEMA = pa.schema([
    ("frame", pa.int64()),
    ("ball_data", pa.struct([("x", pa.float64()), ("y", pa.float64())])),
    ("player_data", pa.list_(pa.struct([("player_id", pa.int64()),
                                        ("joints", pa.struct([(j, _XYZ) for j in USED]))]))),
])


def around_passes(mid: int) -> pd.DataFrame:
    """One row per pass and pose frame within HALF frames of the possession's last frame."""
    ev = sc.read_events(mid, columns=["event_id", "event_type", "end_type", "player_id",
                                      "frame_end"])
    passes = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass")].dropna()
    centre = pose.pose_frame(passes.frame_end.to_numpy())
    rows = [(e, int(p), f) for e, p, c in zip(passes.event_id, passes.player_id, centre)
            for f in range(int(np.floor(c)) - HALF, int(np.ceil(c)) + HALF + 1)]
    return pd.DataFrame(rows, columns=["event_id", "player_id", "pose_frame_id"])


def read_pose(mid: int, frames: np.ndarray) -> pd.DataFrame:
    """The pose file's ball and every listed player's foot and mid-hip joints, on `frames` only."""
    options = pajson.ParseOptions(explicit_schema=_SCHEMA, unexpected_field_behavior="ignore")
    parts = []
    with zipfile.ZipFile(pose.archive(mid)) as zf, zf.open(f"{mid}.jsonl") as fh:
        for batch in pajson.open_json(fh, parse_options=options):
            keep = np.isin(batch.column("frame").to_numpy(), frames)
            if not keep.any():
                continue
            t = pa.Table.from_batches([batch.filter(pa.array(keep))]).combine_chunks()
            listed = t["player_data"]
            flat, parent = pc.list_flatten(listed), pc.list_parent_indices(listed)
            joints = pc.struct_field(flat, "joints")
            cols = {"pose_frame_id": pc.take(t["frame"], parent).to_numpy(),
                    "player_id": pc.struct_field(flat, "player_id").to_numpy()}
            for a in "xy":
                cols[f"ball_{a}"] = pc.take(pc.struct_field(t["ball_data"], a), parent).to_numpy(
                    zero_copy_only=False)
            for j in USED:
                xyz = pc.struct_field(pc.struct_field(joints, j), "xyz")
                for k, a in enumerate("xy"):
                    cols[f"{j}_{a}"] = pc.list_element(xyz, k).to_numpy(zero_copy_only=False)
            parts.append(pd.DataFrame(cols))
    return pd.concat(parts, ignore_index=True)


def tracking_at(mid: int, pose_frames: np.ndarray,
                player_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tracking's ball and each player's point at each pose frame, linear between frames."""
    fr = cache.load(mid, "frames", columns=["frame_id", "ball_x", "ball_y"]).set_index("frame_id")
    pl = cache.load(mid, columns=["frame_id", "player_id", "x", "y"]).set_index(
        ["frame_id", "player_id"])
    t = pose.tracking_frame(pose_frames)
    lo, hi = np.floor(t).astype(int), np.ceil(t).astype(int)
    u = (t - lo)[:, None]

    def point(f: np.ndarray) -> np.ndarray:
        return pl.reindex(pd.MultiIndex.from_arrays([f, player_ids])).to_numpy(float)

    ball = (1 - u) * fr.reindex(lo).to_numpy(float) + u * fr.reindex(hi).to_numpy(float)
    return ball, (1 - u) * point(lo) + u * point(hi)


def nearest_foot(ball: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """Distance from each row's ball (R, 2) to its nearest resolved foot joint (R, 8, 2), inf
    when none is resolved."""
    d = np.hypot(*(feet - ball[:, None, :]).transpose(2, 0, 1))
    return np.min(d, axis=1, initial=np.inf, where=np.isfinite(d))


def pass_distances(mid: int) -> pd.DataFrame:
    """Each pass with the passer's feet resolved: its A, B and C distances, the minimum over its
    pose frames."""
    want = around_passes(mid)
    d = want.merge(read_pose(mid, np.unique(want.pose_frame_id)), on=["pose_frame_id", "player_id"])
    feet = np.stack([d[[f"{j}_x", f"{j}_y"]].to_numpy(float) for j in FEET], axis=1)
    hip = d[["midHip_x", "midHip_y"]].to_numpy(float)
    ball, point = tracking_at(mid, d.pose_frame_id.to_numpy(), d.player_id.to_numpy())
    d = d.assign(A=nearest_foot(d[["ball_x", "ball_y"]].to_numpy(float), feet),
                 B=nearest_foot(ball, feet + (point - hip)[:, None, :]),
                 C=nearest_foot(ball, feet))
    per_pass = d.groupby("event_id")[["A", "B", "C"]].min()
    return per_pass[np.isfinite(per_pass).all(axis=1)].assign(match=mid)


if __name__ == "__main__":
    t0 = time.perf_counter()
    # One worker per match leaves Arrow's parser its own threads.
    res = pd.concat(Parallel(n_jobs=len(pose.matches()))(delayed(pass_distances)(m)
                                                         for m in pose.matches()))
    for name, g in [("both", res), *res.groupby("match")]:
        print(f"{name}: {len(g)} passes with the passer's feet resolved")
        for c in "ABC":
            print(f"  {c}: median {g[c].median():.3f} m, p90 {g[c].quantile(.9):.3f} m, "
                  f"within {FOOT_M} m {np.mean(g[c] <= FOOT_M):.1%}")
    print(f"{time.perf_counter() - t0:.1f} s")
