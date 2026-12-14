"""frame_maps' torch path against the map-by-map numpy path, on real frames.

`vision.frame_maps` builds every player's map of a frame at once through torch in float32, on the
GPU when there is one; with `device="numpy"` it builds them one at a time through `Vision.compute`
in float64. This takes frames of one match, every player facing its direction of travel with the
shoulders the same way, and compares the two:

- the cells where they part by more than APART, and whether each sits on one of the model's two hard
  thresholds, the wedge's edge or the start of a shadow, where float32 and float64 can fall on
  either side and the map jumps;
- the largest gap off those cells, and the 99.999th percentile of every cell's gap;
- the wall-clock of each path on the first frame, best of several runs, and what a match's frames
  with players would take on each.

Run: python docs/research/checks/vision_frame_maps.py
"""
import time

import numpy as np
import torch

from trackviz import cache, orientation, vision
from trackviz.io import skillcorner as sc

MATCH_ID, N_FRAMES, SEED = 1996435, 20, 0
APART, ON_EDGE_RAD, ON_SHADOW_M = 1e-3, 1e-5, 1e-4


def frames(rng: np.random.Generator) -> tuple[list[tuple[np.ndarray, ...]], int]:
    """x, y, heading and speed of the players of N_FRAMES random frames where every player has a
    facing, and how many frames of the match carry players."""
    players = cache.load(MATCH_ID, columns=["frame_id", "period", "player_id", "x", "y", "vx",
                                            "vy"])
    players = players.join(orientation.from_velocity(players, sc.FPS)[["head_angle", "vel"]])
    tracked = players.frame_id.nunique()
    players = players[players.head_angle.notna().groupby(players.frame_id).transform("all")]
    picked = rng.choice(players.frame_id.unique(), N_FRAMES, replace=False)
    return [tuple(players.loc[players.frame_id == f, c].to_numpy(float)
                  for c in ("x", "y", "head_angle", "vel")) for f in picked], tracked


def on_thresholds(x: np.ndarray, y: np.ndarray, head: np.ndarray, cells: tuple[np.ndarray, ...],
                  grid: vision.Vision) -> tuple[np.ndarray, np.ndarray]:
    """For cells given as (observer, row, column): on the wedge's edge, and where a shadow starts,
    the nearest of an occluder's centre and shoulders."""
    obs, iy, ix = cells
    gx, gy = grid.gx[iy, ix], grid.gy[iy, ix]
    off_head = np.abs(vision.wrap(np.arctan2(gy - y[obs], gx - x[obs]) - head[obs]))
    edge = np.abs(off_head - grid.half_angle) < ON_EDGE_RAD
    dist, half = np.hypot(gx - x[obs], gy - y[obs]), grid.human_width_m / 2
    gap = np.full(len(obs), np.inf)
    for j in range(len(x)):
        shoulders = [np.hypot(x[j] + half * np.cos(head[j] + s) - x[obs],
                              y[j] + half * np.sin(head[j] + s) - y[obs])
                     for s in (np.pi / 2, -np.pi / 2)]
        near = np.minimum.reduce([np.hypot(x[j] - x[obs], y[j] - y[obs]), *shoulders])
        gap = np.minimum(gap, np.where(obs == j, np.inf, np.abs(dist - near)))
    return edge, gap < ON_SHADOW_M


def best_ms(args: tuple, device: str, runs: int) -> float:
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        vision.frame_maps(*args, device=device)
        times.append(time.perf_counter() - t)
    return 1000 * min(times)


def main() -> None:
    match = sc.read_match(MATCH_ID)
    pitch = (match.pitch_length, match.pitch_width)
    grid = vision.Vision(0.0, 0.0, 0.0, 0.0, pitch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scenes, tracked = frames(np.random.default_rng(SEED))
    gaps, apart, edge_n, shadow_n, off = [], 0, 0, 0, 0.0
    for x, y, head, speed in scenes:
        args = (x, y, head, speed, head, pitch)
        gap = np.abs(vision.frame_maps(*args, device=device)
                     - vision.frame_maps(*args, device="numpy"))
        cells = np.nonzero(gap > APART)
        edge, shadow = on_thresholds(x, y, head, cells, grid)
        apart += len(cells[0])
        edge_n += int(edge.sum())
        shadow_n += int((shadow & ~edge).sum())
        gap[tuple(c[edge | shadow] for c in cells)] = 0.0
        off = max(off, gap.max())
        gaps.append(gap.astype(np.float32).ravel())

    x, y, head, speed = scenes[0]
    args = (x, y, head, speed, head, pitch)
    vision.frame_maps(*args, device=device)                                   # warm the kernels
    timed = {f"torch, {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}":
             best_ms(args, device, 10)}
    if device == "cuda":
        timed[f"torch, CPU, {torch.get_num_threads()} threads"] = best_ms(args, "cpu", 3)
    timed["numpy, map by map"] = best_ms(args, "numpy", 2)

    every = np.concatenate(gaps)
    print(f"{len(scenes)} frames of match {MATCH_ID}, {every.size:,} cells compared; apart by more "
          f"than {APART:g}: {apart}, of which on the wedge's edge {edge_n}, where a shadow starts "
          f"{shadow_n}, on neither {apart - edge_n - shadow_n}")
    print(f"largest gap off those cells {off:.6f}; 99.999th percentile of every cell's gap, those "
          f"cells excluded, {np.percentile(every, 99.999):.6f}\n")
    print(f"| path | ms for the 22 maps of one frame | the match's {tracked:,} frames with "
          "players |\n|---|---:|---:|")
    for path, ms in timed.items():
        print(f"| {path} | {ms:.0f} | {ms * tracked / 60000:,.0f} min |")


if __name__ == "__main__":
    main()
