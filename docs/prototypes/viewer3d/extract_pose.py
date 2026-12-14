"""Pull the 29 joints of the goal window out of the 1996435 archive into joints.parquet, beside
this file. The clip is set here once, and every script here imports it: Klimala's goal, in
tracking frames at 10 fps, as a window of trackviz.viewer (`CLIP`). It ends as the ball reaches the
goal mouth, since after F1 the tracking runs it along the goal line towards the corner flag without
ever crossing it."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trackviz import pose
from trackviz.viewer import Window

HERE = Path(__file__).resolve().parent
MID, F0, F1 = 1996435, 28130, 28206
CLIP = Window(MID, F0, F1)
# the frame of the clip whose annealing's search its page plays, the one the video's search and
# its tests read
SUGGEST = 28163


def main() -> None:
    p0, p1 = int(np.ceil(pose.pose_frame(F0))), int(np.floor(pose.pose_frame(F1)))
    t0 = time.perf_counter()
    parts, last_max, n_batches = [], -1, 0
    for b in pose.stream_joints(MID, pose.JOINTS):
        n_batches += 1
        # an empty batch: no joint resolved anywhere in it
        if b.empty:
            continue
        ids = b.pose_frame_id.to_numpy()
        assert ids.min() >= last_max, "archive not sorted by frame"
        last_max = ids.max()
        parts.append(b[(ids >= p0) & (ids <= p1)])
        if ids.min() > p1:
            break
    joints = pd.concat(parts, ignore_index=True)
    joints.to_parquet(HERE / "joints.parquet")
    print(f"{n_batches} batches, {time.perf_counter() - t0:.0f} s; pose frames {p0}-{p1}: "
          f"{joints.pose_frame_id.nunique()} frames, {len(joints)} player rows, "
          f"{joints.nose_x.notna().sum()} with joints")


if __name__ == "__main__":
    main()
