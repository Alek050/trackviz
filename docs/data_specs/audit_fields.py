"""Inventory every field the open data carries and write fields.md, the atlas the layers draw from.

Run, with the package installed: python docs/data_specs/audit_fields.py --jobs 20
Dynamic events and phases of play are read whole, one worker per match; the tracking contributes
the keys of its first tracked frame, the match sheet its keys, the season aggregates their headers.
fields.md is overwritten on every run, in this folder or the one --out names, and never edited by
hand.
"""
import argparse
import json
import pathlib
import sys
import time

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from trackviz.config import data_dir
from trackviz.io import skillcorner as sc

OUT = pathlib.Path(__file__).resolve().parent
TYPES = {"player_possession": "PP", "passing_option": "PO", "on_ball_engagement": "OBE",
         "off_ball_run": "OBR"}
MAX_VALUES = 8


def read_match(mid: int, root: sc.Root) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(sc.match_file(mid, "dynamic_events.csv", root), low_memory=False)
    phases = pd.read_csv(sc.match_file(mid, "phases_of_play.csv", root), low_memory=False)
    return events, phases


def _values(s: pd.Series) -> str:
    counts = s.value_counts()
    if len(counts) > MAX_VALUES:
        return f"{len(counts):,} distinct"
    return ", ".join(f"`{k}` {v:,}" for k, v in counts.items())


def _keys(obj: dict, prefix: str = "") -> list[str]:
    """Dotted keys of a nested dict; a list of dicts contributes the keys of its first item."""
    out = []
    for k, v in obj.items():
        if isinstance(v, dict):
            out += _keys(v, f"{prefix}{k}.")
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out += _keys(v[0], f"{prefix}{k}[].")
        else:
            out.append(f"{prefix}{k}")
    return out


def _events(events: pd.DataFrame) -> list[str]:
    types = events.event_type
    lines = ["## Dynamic events", "",
             f"{len(events):,} rows and {events.shape[1]} columns over the "
             f"{events.match_id.nunique()} matches. Each cell",
             "is the share of rows of that event type where the field is filled.", "",
             "| column | " + " | ".join(TYPES.values()) + " | values |",
             "|---|" + "---|" * len(TYPES) + "---|"]
    for col in events.columns:
        fill = [events.loc[types == t, col].notna().mean() for t in TYPES]
        cells = " | ".join(f"{f:.2f}" if f else "" for f in fill)
        lines.append(f"| `{col}` | {cells} | {_values(events[col])} |")
    return lines


def _phases(phases: pd.DataFrame) -> list[str]:
    lines = ["", "## Phases of play", "",
             f"{len(phases):,} phases and {phases.shape[1]} columns.", "",
             "| column | filled | values |", "|---|---|---|"]
    lines += [f"| `{c}` | {phases[c].notna().mean():.2f} | {_values(phases[c])} |"
              for c in phases]
    return lines


def _files(root: sc.Root) -> list[str]:
    mid = sc.match_ids(root)[0]
    sheet = json.loads(sc.match_file(mid, "match.json", root).read_text(encoding="utf-8"))
    with sc.match_file(mid, "tracking_extrapolated.jsonl", root).open(encoding="utf-8") as fh:
        frame = next(f for f in map(json.loads, fh) if f.get("player_data"))
    lines = ["", "## Tracking, one frame", "",
             "Keys of the first frame that carries players, in the JSONL.", "",
             ", ".join(f"`{k}`" for k in _keys(frame)), "",
             "## Match sheet", "",
             "Keys of `match.json`; `players[]` shows the first player's.", "",
             ", ".join(f"`{k}`" for k in _keys(sheet))]
    for kind in ["physical", "obr", "passing"]:
        csv = data_dir(root) / "aggregates" / f"aus1league_{kind}aggregates_20242025.csv"
        cols = pd.read_csv(csv, nrows=0).columns
        lines += ["", f"## Season aggregates, `{kind}`", "", f"{len(cols)} columns: "
                  + ", ".join(f"`{c}`" for c in cols)]
    return lines


def render(parts: list[tuple[pd.DataFrame, pd.DataFrame]], root: sc.Root) -> str:
    events = pd.concat([e for e, _ in parts], ignore_index=True)
    phases = pd.concat([p for _, p in parts], ignore_index=True)
    head = ["# Fields", "",
            "Written by `audit_fields.py`; do not edit by hand. Every field the open data carries,",
            "and how full it is. PP is a player possession, PO a passing option, OBE an on-ball",
            "engagement and OBR an off-ball run.", ""]
    return "\n".join(head + _events(events) + _phases(phases) + _files(root)) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--root", help="open-data directory; by default TRACKVIZ_DATA, else the first "
                                   "data/ holding matches/ from here upwards or beside the package")
    ap.add_argument("--out", type=pathlib.Path, default=OUT,
                    help="the folder fields.md is written to; this one by default")
    args = ap.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=args.jobs)(delayed(read_match)(m, args.root)
                                           for m in sc.match_ids(args.root))
    target = args.out / "fields.md"
    target.write_text(render(parts, args.root), encoding="utf-8")
    print(f"wrote {target.name}: {len(parts)} matches in {time.perf_counter() - t0:.1f} s "
          f"with {args.jobs} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
