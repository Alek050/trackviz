"""What a script refits on the matches present, read back by the layers that use it: the marking
model's weights, spread and chance of staying (docs/research/checks/marking.py --fit), and the
smallest value the marking and the pressing lanes draw (docs/research/checks/lane_floors.py), both
run by rebuild.py at the repository's root.

Each refit is a parquet under the data's `derived/`, stamped with the size and modification time of
every file of the matches it was fitted on (`trackviz.cache.stamp`). A layer reads it where it
exists, and its shipped values where it does not or where no data is found. A refit that fails its
own rule is never written, so the layer keeps the fit it had.

    refits.read(refits.MARKING)                  # the marking fit, one row, or None
    refits.floor("pressing_intensity", 0.05)     # the refitted floor, or the shipped one
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import cache
from .config import cache_dir
from .io import skillcorner as sc
from .io.skillcorner import Root

MARKING, FLOORS = "marking_fit_v1", "lane_floors_v1"


def path(table: str, root: Root = None) -> Path:
    """Where a refit lives."""
    return cache_dir(root) / f"{table}.parquet"


def sources(root: Root = None) -> dict[str, Path]:
    """The files a refit reads: each match's sheet, tracking, events and phases."""
    return {f"{m}_{s}": sc.match_file(m, s, root) for m in sc.match_ids(root)
            for s in ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv",
                      "phases_of_play.csv")}


def write(table: str, df: pd.DataFrame, root: Root = None) -> Path:
    """`df` as the refit `table`, stamped with the files of the matches present."""
    target = path(table, root)
    # every match's files in the stamp, so `cache.fresh` tells a refit of other matches
    cache.write(df, target, cache.stamp(sources(root)))
    return target


def read(table: str, root: Root = None) -> pd.DataFrame | None:
    """A refit, or None where it has not been written or no data is found."""
    try:
        target = path(table, root)
    except FileNotFoundError:
        return None
    return pd.read_parquet(target) if target.exists() else None


def floor(layer: str, shipped: float, root: Root = None) -> float:
    """The smallest value `layer` draws as a lane: its refit where there is one, else `shipped`."""
    t = read(FLOORS, root)
    rows = None if t is None else t.loc[t["layer"] == layer, "floor"]
    return shipped if rows is None or rows.empty else float(rows.iloc[0])


def set_floor(layer: str, value: float, root: Root = None) -> Path:
    """Write `layer`'s refitted floor, keeping the other layers' rows."""
    t = read(FLOORS, root)
    rows = pd.DataFrame({"layer": [layer], "floor": [float(value)]})
    if t is not None:
        rows = pd.concat([t[t["layer"] != layer], rows], ignore_index=True)
    return write(FLOORS, rows.sort_values("layer", ignore_index=True), root)
