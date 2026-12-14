"""How much the vision map depends on its grid, on real frames.

A shadow narrows with the occluder's distance (Formula 6), so a far occluder's shadow can be
thinner than a cell, and whether a point reads as hidden then depends on where the cells fall; the
grid also divides each shadow and the field of view by its own maximum. This takes frames of one
match, with an observer moving in each, facing its direction of travel, and the other players as
occluders facing theirs, and compares the grid at several resolutions with `Vision.at`, the same
formulas at exact points:

- a point: the map read at probe points inside the observer's cone, against the exact value;
- an area: the map's mean over the pitch times its area, against the exact one on a fine midpoint
  grid; a percentage of an area observed is this kind of number;
- the time one map takes.

Frames run in parallel, one per worker; the frames and probes are drawn in the main process in
the serial order, so the errors are the same as a serial run's and only the timings move: in
parallel the workers share memory bandwidth and each map takes about three times longer, so the
single-core cost of a map is the one --jobs 1 prints.

Run: python docs/research/checks/vision_resolution.py --jobs 20
"""
import argparse
import time

import numpy as np
from joblib import Parallel, delayed, parallel_config

from trackviz import cache, orientation
from trackviz.io import skillcorner as sc
from trackviz.vision import Vision

MATCH_ID, N_FRAMES, N_PROBES, SEED = 1996435, 40, 2000, 0
RESOLUTIONS = (1.0, 2.0, 3.0, 5.0, 10.0)
EXACT_CELLS_PER_METRE = 20.0
MIN_AREA_M2 = 10.0     # a cone that holds less of the pitch has no area worth a relative error


def exact_area(vis: Vision, ox: np.ndarray, oy: np.ndarray, facing: np.ndarray) -> float:
    """The map's integral over the pitch in m², by the midpoint rule on a fine grid of exact points,
    fifty rows at a time."""
    length, width = vis.pitch
    step = 1 / EXACT_CELLS_PER_METRE
    xs = np.arange(-length / 2 + step / 2, length / 2, step)
    ys = np.arange(-width / 2 + step / 2, width / 2, step)
    total = sum(vis.at(*np.meshgrid(xs, ys[k:k + 50]), ox, oy, facing).sum()
                for k in range(0, len(ys), 50))
    return float(total * step * step)


def scenes(rng: np.random.Generator) -> list[dict]:
    """Observer and occluders of N_FRAMES random frames where every player has a facing and the
    observer moves at MIN_SPEED_MS or more."""
    match = sc.read_match(MATCH_ID)
    players = cache.load(MATCH_ID, columns=["frame_id", "period", "player_id", "x", "y",
                                            "vx", "vy"])
    players = players.join(orientation.from_velocity(players, sc.FPS)[["head_angle", "vel"]])
    players = players[players.head_angle.notna().groupby(players.frame_id).transform("all")]
    out = []
    for f in rng.permutation(players.frame_id.unique()):
        at = players[players.frame_id == f]
        moving = np.flatnonzero(at.vel.to_numpy() >= orientation.MIN_SPEED_MS)
        if len(moving) == 0:
            continue
        i = rng.choice(moving)
        me, others = at.iloc[i], at.drop(at.index[i])
        out.append({"x": me.x, "y": me.y, "head_angle": me.head_angle, "speed": me.vel,
                    "pitch": (match.pitch_length, match.pitch_width),
                    "occluders": (others.x.to_numpy(float), others.y.to_numpy(float),
                                  others.head_angle.to_numpy(float))})
        if len(out) == N_FRAMES:
            return out
    return out


def probes(vis: Vision, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Up to N_PROBES points uniform over the part of the pitch inside the observer's cone, fewer
    when the cone holds under a fiftieth of the pitch, as it does for a player facing out of it."""
    length, width = vis.pitch
    x = rng.uniform(-length / 2, length / 2, 50 * N_PROBES)
    y = rng.uniform(-width / 2, width / 2, 50 * N_PROBES)
    off_head = orientation.wrap(np.arctan2(y - vis.y, x - vis.x) - vis.head_angle)
    inside = np.abs(off_head) <= vis.half_angle
    return x[inside][:N_PROBES], y[inside][:N_PROBES]


def measure(scene: dict, px: np.ndarray, py: np.ndarray) -> tuple[float, dict]:
    """One frame: the exact area observed, and per resolution the time, the point errors and the
    area's relative error."""
    occ = scene["occluders"]
    s = {k: v for k, v in scene.items() if k != "occluders"}
    base = Vision(**s)
    truth, area = base.at(px, py, *occ), exact_area(base, *occ)
    out = {}
    for r in RESOLUTIONS:
        vis = Vision(**s, cells_per_metre=r)
        t0 = time.perf_counter()
        surface = vis.compute(*occ)
        ms = 1000 * (time.perf_counter() - t0)
        length, width = vis.pitch
        rel = surface.mean() * length * width / area - 1 if area >= MIN_AREA_M2 else None
        out[r] = (ms, np.abs(vis.sample(surface, px, py) - truth), rel)
    return area, out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=1)
    jobs = parser.parse_args().jobs
    rng = np.random.default_rng(SEED)
    todo = [(s, *probes(Vision(**{k: v for k, v in s.items() if k != "occluders"}), rng))
            for s in scenes(rng)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        done = Parallel(n_jobs=jobs)(delayed(measure)(*t) for t in todo)
    areas = [a for a, _ in done]
    rows = {r: {"ms": [o[r][0] for _, o in done], "point": [o[r][1] for _, o in done],
                "area": [o[r][2] for _, o in done if o[r][2] is not None]} for r in RESOLUTIONS}

    n_probes = sum(len(p) for p in rows[RESOLUTIONS[0]]["point"])
    n_areas = len(rows[RESOLUTIONS[0]]["area"])
    print(f"{len(areas)} frames of match {MATCH_ID}, {n_probes:,} probes, {n_areas} areas of "
          f"{MIN_AREA_M2:.0f} m² or more; exact area observed: median {np.median(areas):.0f} m²\n")
    print("| cells per metre | ms per map | point: median abs error | p99 | share over 0.1 "
          "| area: median relative error | p95 of abs |\n|---:|---:|---:|---:|---:|---:|---:|")
    for r, m in rows.items():
        point, area = np.concatenate(m["point"]), np.array(m["area"])
        print(f"| {r:g} | {np.median(m['ms']):.0f} | {np.median(point):.4f} | "
              f"{np.percentile(point, 99):.3f} | {(point > 0.1).mean():.2%} | "
              f"{np.median(area):+.2%} | {np.percentile(np.abs(area), 95):.2%} |")


if __name__ == "__main__":
    main()
