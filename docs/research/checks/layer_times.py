"""Every registered layer of one frame run on real frames of the open data, with its time per frame:
the stack's smoke test (a library works once it has run on a real frame of this data) and what each
layer costs a figure, a video or the 3D viewer. A map is left out: it covers a span and is drawn
once, in 2D alone (`trackviz.maps`).

Each layer is built as the viewer runs it, on its own defaults, OBSO on the package's location xG
(`trackviz.viewer.layers.built`), and run on every STEP-th tracked frame of a passage of one match.
The first frame is timed apart, since a layer reads there once what it reads across the match (a
phase's stretch, a cached fit, a model's import); the others give the median and the 90th
percentile per frame, the scene's serving of the frame left out. A layer that raises is reported
with its error, and the run exits with one.

    python docs/research/checks/layer_times.py                       # 1996435, 28063 to 28213
    python docs/research/checks/layer_times.py --match 1925299 --first 44214 --last 44290
"""
import argparse
import sys
import time

import numpy as np

from trackviz.layers import Layer, available, run
from trackviz.maps import Map
from trackviz.scene import Scene
from trackviz.viewer.layers import built

MATCH, FIRST, LAST, STEP = 1996435, 28063, 28213, 5


def timed(layer: Layer, scene: Scene, frames: list[int]) -> tuple[float, list[float], str]:
    """The first frame's seconds, the other frames' seconds, and the output types the last frame
    returned."""
    seconds, kinds = [], ""
    for f in frames:
        ctx = scene.at(f)
        t0 = time.perf_counter()
        out = run(layer, ctx)
        seconds.append(time.perf_counter() - t0)
        kinds = ", ".join(type(o).__name__ for o in out) or "nothing"
    return seconds[0], seconds[1:], kinds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=MATCH)
    ap.add_argument("--first", type=int, default=FIRST)
    ap.add_argument("--last", type=int, default=LAST)
    ap.add_argument("--step", type=int, default=STEP)
    a = ap.parse_args()
    t0 = time.perf_counter()
    scene = Scene.load(a.match)
    tracked = set(scene.players["frame_id"])
    frames = [f for f in range(a.first, a.last + 1, a.step) if f in tracked]
    print(f"match {a.match} loaded in {time.perf_counter() - t0:.2f} s; {len(frames)} tracked "
          f"frames from {a.first} to {a.last}, every {a.step}")
    print(f"{'layer':<24}{'first s':>8}{'median ms':>11}{'p90 ms':>9}  outputs")
    names = sorted(n for n, cls in available().items() if not issubclass(cls, Map))
    failed = []
    for name in names:
        try:
            (layer,) = built([name])
            first, rest, kinds = timed(layer, scene, frames)
        except Exception as e:
            failed.append(name)
            print(f"{name:<24}FAILED, {type(e).__name__}: {e}")
            continue
        print(f"{name:<24}{first:>8.2f}{1000 * np.median(rest):>11.1f}"
              f"{1000 * np.percentile(rest, 90):>9.1f}  {kinds}")
    print(f"{len(names) - len(failed)} of {len(names)} layers ran")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
