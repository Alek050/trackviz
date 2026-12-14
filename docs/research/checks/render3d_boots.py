"""Where a kick's boot loses its speed: for each kick off a boot in the windows of a whole
match's build, the speed its ball asks of the boot, as `prototypes/viewer3d/check_realism.py`
reads it, and how fast the foot moves the ball's way on the touch's frame at each stage of the
build: the provider's foot joints as they come, under the fit's plain filter, under the shorter
one it keeps round a kick, and the boot as drawn. Each speed is read as the check reads the
boot's, over the two pose frames either side of the touch, so the stages compare like with like;
the fastest the raw joints move that way within the touch's search is given beside them.

    python docs/research/checks/render3d_boots.py MATCH STORE
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "prototypes" / "viewer3d"))
import check_realism as cr  # noqa: E402

from trackviz import avatar, ball as flight, kit, pose  # noqa: E402
from trackviz.io import skillcorner as sc  # noqa: E402
from trackviz.offside import TOUCH_ENDS  # noqa: E402
from trackviz.viewer import Window, pack  # noqa: E402
from trackviz.viewer.data import SEARCH, at_pose, bodies, tracking  # noqa: E402

FEET = [pose.JOINTS.index(f"{s}{j}") for s in "lr" for j in ("BigToe", "SmallToe", "Heel", "Ankle")]
STAGES = ("the pose's joints", "plain filter", "kick's filter", "boot as drawn")

match_id, store = int(sys.argv[1]), Path(sys.argv[2])
av = kit.dress(avatar.Avatar.build()).with_correctives(
    torch.as_tensor(np.load(store / "basis.npy").astype(np.float32)))
match, joints = sc.read_match(match_id), pose.load_joints(match_id)
rows = []
for path in sorted(store.glob("w_*.bin")):
    blob = path.read_bytes()
    meta = pack.header(blob)["meta"]
    d = cr.built(match_id, blob, av)
    wb = Window(match_id, *meta["build"])
    i0 = int(np.ceil(pose.pose_frame(meta["f0"]))) - wb.p0
    _, _, order, xy, _ = tracking(match, wb)
    index = {p: i for i, p in enumerate(order)}
    seen = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                  & joints.pose_frame_id.between(wb.p0, wb.p0 + wb.p - 1)]
    k, n, body, _ = bodies(seen, index, at_pose(xy, wb), wb)
    part = {(int(c), int(s)): str(p) for (c, s), p in zip(d["contacts"], d["contact_part"])}
    step, left = np.diff(d["ball"][:, :2], axis=0) * sc.FPS, int(d["left"])
    for slot, event, tracked in d["kicks"]:
        mine = [c for (c, s), kind in zip(d["met"], d["met_kind"])
                if s == slot and kind in TOUCH_ENDS]
        if not mine:
            continue
        c = min(mine, key=lambda x: abs(x - event))
        if part.get((int(c), int(slot)), "boot") != "boot":
            continue
        way, speed = flight.leaving(d["ball"], int(tracked), sc.FPS)
        before = step[max(tracked - round(flight.LEAVE_S * sc.FPS), 0):max(tracked - 1, 1)]
        came = float(before.mean(0) @ way) if len(before) else 0.0
        asked = (speed + (cr.FOOT_RATIO - 1) * max(came, 0.0)) / cr.FOOT_RATIO
        span = np.arange(max(c - 1, 0), min(c + 1, len(d["boots"]) - 1) + 1)
        drawn = max(float((((boot[-1] - boot[0]) / ((len(span) - 1) / pose.POSE_FPS))[:, :2]
                           @ way).max())
                    for boot in (d["boots"][span, slot, :left], d["boots"][span, slot, left:]))
        his = np.flatnonzero(n == slot)
        his = his[np.argsort(k[his])]
        frames, raw, nobody = k[his], body[his], np.zeros(len(his), int)

        def along(x: np.ndarray, at: int) -> float:
            """The fastest foot joint the ball's way over the two pose frames either side of
            `at`, m/s; NaN where the pose has neither."""
            i = np.searchsorted(frames, at)
            if not (0 < i < len(frames) - 1 and frames[i - 1] == at - 1
                    and frames[i + 1] == at + 1):
                return np.nan
            return float(np.nanmax((x[i + 1, FEET, :2] - x[i - 1, FEET, :2]) @ way)
                         * pose.POSE_FPS / 2)

        sharp = avatar.strikes(frames, nobody, [(0, int(event) + i0)])
        stages = [along(raw, c + i0), along(avatar.smooth(raw, frames, nobody), c + i0),
                  along(avatar.smooth(raw, frames, nobody, sharp), c + i0), drawn]
        near = [along(raw, at) for at in range(event + i0 - SEARCH, event + i0 + SEARCH + 1)]
        peak = int(np.nanargmax(near)) - SEARCH if np.isfinite(near).any() else 0
        rows.append((meta["number"], str(d["name"][slot]), int(c - event), speed, asked, *stages,
                     float(np.nanmax(near)) if np.isfinite(near).any() else np.nan, peak))
        print(f"window {rows[-1][0]}, {rows[-1][1]:22s} touch {rows[-1][2]:+d}: the ball leaves at "
              f"{speed:4.1f} and asks {asked:4.1f} m/s; " + ", ".join(
                  f"{name} {v:4.1f}" for name, v in zip(STAGES, stages))
              + f"; the raw joints' fastest within the search {rows[-1][9]:4.1f}, "
              f"{peak:+d} frames from the event")

table = np.array([r[4:10] for r in rows], float)
print(f"{len(rows)} kicks off a boot. As fast as the ball asks or faster: "
      + ", ".join(f"{name} {int((table[:, 1 + i] >= table[:, 0]).sum())}"
                  for i, name in enumerate(STAGES))
      + f", the raw joints' fastest within the search {int((table[:, 5] >= table[:, 0]).sum())}")
print("median share of the speed asked: "
      + ", ".join(f"{name} {np.nanmedian(table[:, 1 + i] / table[:, 0]):.2f}"
                  for i, name in enumerate(STAGES))
      + f", the raw joints' fastest {np.nanmedian(table[:, 5] / table[:, 0]):.2f}")
