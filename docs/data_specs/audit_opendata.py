"""Measure the SkillCorner open data as delivered. Every number in measured.md comes from here.

An inventory of the raw files, so the tracking is parsed here with the fields the package never
reads (detection flags) alongside those it does. One worker per match, each holding that match's
tracking as Arrow columns. Frame-to-frame player speeds come back to the parent, which takes their
quantiles over every match at once.

Run, with the package installed: python docs/data_specs/audit_opendata.py --jobs 20
Then: python docs/data_specs/render_measured.py
Both take --out DIR, the folder they write to, this one by default.
"""
import argparse
import collections
import json
import pathlib
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pajson
from joblib import Parallel, delayed, parallel_config

from trackviz.config import data_dir
from trackviz.io import skillcorner as sc
from trackviz.kinematics import MAX_SPEED_MS

OUT = pathlib.Path(__file__).resolve().parent
_RAW = pa.schema([
    ("frame", pa.int64()), ("period", pa.int64()),
    ("ball_data", pa.struct([("z", pa.float64()), ("is_detected", pa.bool_())])),
    ("player_data", pa.list_(pa.struct([("player_id", pa.int64()), ("x", pa.float64()),
                                        ("y", pa.float64()), ("is_detected", pa.bool_())]))),
])


def _count(mask: pa.Array | pa.ChunkedArray) -> int:
    return int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0)


def audit_match(mid: int, root: sc.Root) -> dict:
    match = sc.read_match(mid, root)
    t = pajson.read_json(sc.match_file(mid, "tracking_extrapolated.jsonl", root),
                         parse_options=pajson.ParseOptions(explicit_schema=_RAW,
                                                           unexpected_field_behavior="ignore"))
    t = t.combine_chunks()
    with_period = pc.is_valid(t["period"])
    n_players = pc.list_value_length(t["player_data"]).filter(with_period)
    tracked = pc.greater(n_players, 0)
    flat = pc.list_flatten(t["player_data"])
    x, y = pc.struct_field(flat, "x"), pc.struct_field(flat, "y")
    ball_z = pc.struct_field(t["ball_data"], "z").filter(with_period)
    z = ball_z.filter(tracked)

    _, players = sc.read_tracking(mid, root, match)
    p = players.sort_values(["player_id", "period", "frame_id"])
    same_run = ((np.diff(p.frame_id) == 1) & (np.diff(p.period) == 0)
                & (np.diff(p.player_id) == 0))
    steps = (np.hypot(np.diff(p.x), np.diff(p.y)) * sc.FPS)[same_run].astype(np.float32)

    events, phases = sc.read_events(mid, root=root), sc.read_phases(mid, root=root)
    pairs = collections.Counter(zip(phases.team_in_possession_phase_type,
                                    phases.team_out_of_possession_phase_type))
    sheet = match.sheet
    return {
        "match_id": mid,
        "date": sheet["date_time"][:10],
        "fixture": f'{sheet["home_team"]["short_name"]} {sheet["home_team_score"]}-'
                   f'{sheet["away_team_score"]} {sheet["away_team"]["short_name"]}',
        "pitch": [match.pitch_length, match.pitch_width],
        "players_on_sheet": len(sheet["players"]),
        "tracking": {
            "frames": t.num_rows,
            "frames_without_period": t.num_rows - _count(with_period),
            "frames_with_22": _count(pc.equal(n_players, 22)),
            "frames_with_none": _count(pc.equal(n_players, 0)),
            "frames_other": _count(pc.and_(pc.not_equal(n_players, 22),
                                           pc.not_equal(n_players, 0))),
            "player_frames": len(flat),
            "pct_player_frames_detected": round(
                100 * _count(pc.struct_field(flat, "is_detected")) / len(flat), 2),
            "pct_frames_ball_detected": round(
                100 * _count(pc.struct_field(t["ball_data"], "is_detected")) / t.num_rows, 2),
            "distinct_player_ids": len(pc.unique(pc.struct_field(flat, "player_id"))),
            "max_abs_x": round(max(abs(pc.min(x).as_py()), abs(pc.max(x).as_py())), 1),
            "max_abs_y": round(max(abs(pc.min(y).as_py()), abs(pc.max(y).as_py())), 1),
            "ball_z": {"tracked_frames": len(z), "missing": _count(pc.is_null(z)),
                       "outside_tracked": _count(pc.is_valid(ball_z.filter(pc.invert(tracked)))),
                       "zero": _count(pc.equal(z, 0.0)), "above_0_5": _count(pc.greater(z, 0.5)),
                       "above_2": _count(pc.greater(z, 2.0)), "max": pc.max(z).as_py()},
        },
        "dynamic_events": {
            "rows": len(events), "cols": len(events.columns),
            "has_epv": any(c.startswith("possession_epv") for c in events.columns),
            "event_types": events.event_type.value_counts().to_dict(),
        },
        "phases_of_play": {
            "rows": len(phases), "cols": len(phases.columns),
            "pairs": {f"{a} | {b}": n for (a, b), n in pairs.most_common()},
        },
        "_steps": steps,
    }


def _data_commit(root: sc.Root) -> str | None:
    """The open-data commit when the data directory is a git checkout, else None."""
    r = subprocess.run(["git", "-C", str(data_dir(root)), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--root", help="open-data directory; by default TRACKVIZ_DATA, else the first "
                                   "data/ holding matches/ from here upwards or beside the package")
    ap.add_argument("--out", type=pathlib.Path, default=OUT,
                    help="the folder measured.json is written to; this one by default")
    args = ap.parse_args()

    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=args.jobs)(delayed(audit_match)(m, args.root)
                                          for m in sc.match_ids(args.root))
    steps = np.concatenate([r.pop("_steps") for r in rows])
    q = np.quantile(steps, [0.99, 0.999, 0.9999])
    out = {
        "source": "https://github.com/SkillCorner/opendata",
        "data_commit": _data_commit(args.root),
        "n_matches": len(rows),
        "steps": {"n": len(steps), "p99": round(float(q[0]), 2), "p99_9": round(float(q[1]), 2),
                  "p99_99": round(float(q[2]), 2), "limit": MAX_SPEED_MS,
                  "above_limit": int((steps > MAX_SPEED_MS).sum()),
                  "max": round(float(steps.max()), 1)},
        "matches": sorted(rows, key=lambda r: (r["date"], r["match_id"])),
    }
    target = args.out / "measured.json"
    target.write_text(json.dumps(out, indent=1, default=int))
    print(f"wrote {target}: {len(rows)} matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
