"""How wrong is orientation when it has to be estimated from positions?

The vision model consumes a head angle. The matches with body pose measure it; the rest have only
positions, so the package estimates it from the direction of travel. This measures that estimate
against the pose, in three errors that fail for different reasons:

    velocity -> shoulders   can the direction of travel stand in for the torso?
    shoulders -> head       how far the head turns off the torso, which no positional estimate sees
    velocity -> head        the total, and the one the vision cone is drawn with

Broken out by speed, because a direction of travel means little for a standing player. The
velocity is the package's own (trackviz.kinematics, from the cache) and the angles are the pose
measurement, unsmoothed, on the pose frames that land exactly on a tracking frame, so no
interpolation enters either side. It also reports the shoulder span the pose measures on every
resolved player-frame, the scale the vision model's occluder width is set against
(trackviz.vision, HUMAN_WIDTH_M).

Run, with the package installed: python docs/data_specs/orientation_error.py --jobs 2
Writes orientation_error.json and orientation_error.md next to this file, or in the folder --out
names.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from trackviz import cache, pose
from trackviz.io.skillcorner import Root
from trackviz.orientation import angular_error

OUT = pathlib.Path(__file__).resolve().parent
SPEED_BINS = [0.0, 0.5, 1.5, 3.0, 5.0, 7.0, np.inf]
SPEED_LABELS = ["<0.5", "0.5-1.5", "1.5-3", "3-5", "5-7", ">7"]
MIN_ROWS = 200      # a band thinner than this reports its n and no quantiles
JUMPS = {"e_vel_sh": "velocity -> shoulders", "e_sh_head": "shoulders -> head",
         "e_vel_head": "**velocity -> head**"}


def _stats(e: np.ndarray) -> dict:
    """Median and tail of an unsigned angular error, in degrees."""
    if len(e) < MIN_ROWS:
        return {"n": int(len(e))}
    d = np.degrees(e)
    return {"n": int(len(d)), "median": round(float(np.median(d)), 1),
            "p25": round(float(np.percentile(d, 25)), 1),
            "p75": round(float(np.percentile(d, 75)), 1),
            "p90": round(float(np.percentile(d, 90)), 1),
            "within_30": round(float((d <= 30).mean() * 100), 1),
            "within_45": round(float((d <= 45).mean() * 100), 1),
            "worse_than_90": round(float((d > 90).mean() * 100), 1)}


def _span(w: pd.Series) -> dict:
    """Quantiles of the measured shoulder span, in metres."""
    w = w.dropna().to_numpy()
    return {"n": int(len(w)), **{k: round(float(np.percentile(w, q)), 3)
                                 for k, q in (("p5", 5), ("median", 50), ("p95", 95))}}


def analyse(mid: int, root: Root) -> dict:
    angles = pose.load_angles(mid, root)
    on_grid = angles.dropna(subset=["frame_id"]).astype({"frame_id": int})
    players = cache.load(mid, "players", columns=["frame_id", "player_id", "vx", "vy", "vel"],
                         root=root)
    d = on_grid.merge(players, on=["frame_id", "player_id"]).dropna(subset=["vx", "vy"])
    travel = np.arctan2(d.vy, d.vx)
    d["e_vel_sh"] = angular_error(travel, d.shoulder_angle)
    d["e_sh_head"] = angular_error(d.shoulder_angle, d.head_angle)
    d["e_vel_head"] = angular_error(travel, d.head_angle)
    d["band"] = pd.cut(d.vel, SPEED_BINS, labels=SPEED_LABELS, right=False)
    return {"match_id": mid, "rows": int(len(d)), "shoulder_span_m": _span(angles.shoulder_width),
            "overall": {k: _stats(d[k].to_numpy()) for k in JUMPS},
            "by_speed": {str(b): {k: _stats(g[k].to_numpy()) for k in JUMPS}
                         for b, g in d.groupby("band", observed=True)}}


def render(results: list[dict]) -> str:
    lines = ["# Orientation error: measured against estimated", "",
             "Written by `orientation_error.py`; do not edit by hand. Both matches with body "
             "pose, on",
             "the pose frames that land exactly on a tracking frame. The estimate is the "
             "direction of",
             "travel from `trackviz.kinematics`; the measurement is the unsmoothed pose.", "",
             "Angles in degrees, unsigned, wrapped to [0, 180]. A random guess on a circle has a",
             "median error of 90 degrees, which is the bar any estimate has to clear.", ""]
    for r in results:
        lines += [f"## Match {r['match_id']}", "",
                  f"{r['rows']:,} player-frames with both a measured pose and a velocity.", "",
                  "| jump | n | median | p25 | p75 | p90 | within 30 | within 45 "
                  "| worse than 90 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, label in JUMPS.items():
            s = r["overall"][k]
            lines.append(f"| {label} | {s['n']:,} | **{s['median']}** | {s['p25']} | {s['p75']} "
                         f"| {s['p90']} | {s['within_30']}% | {s['within_45']}% "
                         f"| {s['worse_than_90']}% |")
        w = r["shoulder_span_m"]
        lines += ["", f"Shoulder span measured by the pose on {w['n']:,} player-frames: median "
                  f"{w['median']:.3f} m, p5 {w['p5']:.3f} m, p95 {w['p95']:.3f} m.",
                  "", "### By speed", "",
                  "| speed (m/s) | n | velocity -> shoulders | shoulders -> head "
                  "| velocity -> head |",
                  "|---|---|---|---|---|"]
        for band, s in r["by_speed"].items():
            a, b, c = s["e_vel_sh"], s["e_sh_head"], s["e_vel_head"]
            if "median" not in a:
                lines.append(f"| {band} | {a['n']:,} | too few | too few | too few |")
                continue
            lines.append(f"| {band} | {a['n']:,} | {a['median']} | {b['median']} "
                         f"| **{c['median']}** |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--root", help="open-data directory; by default TRACKVIZ_DATA, else the first "
                                   "data/ holding matches/ from here upwards or beside the package")
    ap.add_argument("--out", type=pathlib.Path, default=OUT,
                    help="the folder both files are written to; this one by default")
    args = ap.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs)(delayed(analyse)(m, args.root)
                                             for m in pose.matches(args.root))
    (args.out / "orientation_error.json").write_text(json.dumps(results, indent=1))
    (args.out / "orientation_error.md").write_text(render(results))
    print(render(results))
    print(f"{time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
