"""The smallest value two layers draw as a lane, each chosen by a criterion written down before it
ran; exploratory, with no sheet. Every tenth frame of every match present, or of the matches given,
with the layers' own defaults, one match per worker. Read over every match present, the floor chosen
is what the layer then draws, written under the data's `derived/` (`trackviz.refits.floor`); where
no floor of the grid meets the criterion nothing is written, the layer keeps the floor it had and
the run exits with an error.

`pressing` (`trackviz.pressing.FLOOR`): the largest floor whose dropped pairs move an attacker's
pressure (Eq. 5 of Bekkers 2025) by 0.05 at most on 95% of the attacker-frames, every frame in
play, so the lanes account for the rings.

`marking` (`trackviz.marking.FLOOR`): the largest floor at which the lanes drawn hold 95% of a
defender's certainty on 95% of the defender-frames, every frame of the provider's organised
defence, so the lanes say whom each defender marks.

    python docs/research/checks/lane_floors.py pressing --jobs 15
    python docs/research/checks/lane_floors.py marking 1996435
"""
import argparse
import sys

import numpy as np
from joblib import Parallel, delayed, parallel_config

from trackviz import layers, marking, pressing, refits
from trackviz.io.skillcorner import match_ids
from trackviz.scene import Scene

STEP, SHARE = 10, 95
FLOORS = {"pressing": (0.05, 0.1, 0.2, 0.3, 0.5), "marking": (0.05, 0.1, 0.2, 0.3)}
LIMIT = {"pressing": 0.05, "marking": 0.95}
LAYER = {"pressing": "pressing_intensity", "marking": "marking"}


def frames(s: Scene, layer: str) -> list[int]:
    """Every STEP-th tracked frame in play, or for marking in an organised defence."""
    tracked = set(s.players["frame_id"].unique())
    rows = s.phase_rows
    blocks = s.phases["team_out_of_possession_phase_type"].isin(marking.BLOCKS).to_numpy()
    keep = [int(f) for f in s.frames.index if f < len(rows) and rows[f] >= 0 and f in tracked
            and (layer == "pressing" or blocks[rows[f]])]
    return keep[::STEP]


def measured(s: Scene, layer: str, f: int) -> np.ndarray | None:
    """Pressing: each attacker's pressure moved by each floor; marking: each defender's certainty
    held by each floor. (rows, floors)."""
    if layer == "pressing":
        c = pressing.chances(s.at(f))
        if c is None:
            return None
        full = pressing.pressure(c)
        return np.stack([np.abs(full - pressing.pressure(c.where(c >= x, 0.0))).to_numpy()
                         for x in FLOORS[layer]], 1)
    (out,) = layers.run(layers.get("marking", floor=0.0), s.at(f))
    if out.pairs.empty:
        return None
    by = out.pairs.groupby("from_id")["strength"]
    return np.stack([by.apply(lambda p, x=x: p[p >= x].sum()).to_numpy() for x in FLOORS[layer]],
                    1)


def rows_of(layer: str, match_id: int) -> tuple[int, np.ndarray]:
    """One match's frames read, and its rows by floor."""
    s = Scene.load(match_id)
    rows = [m for m in (measured(s, layer, f) for f in frames(s, layer)) if m is not None]
    return len(rows), np.concatenate(rows) if rows else np.empty((0, len(FLOORS[layer])))


def choose(layer: str, m: np.ndarray) -> float | None:
    """The largest floor of the grid that meets the layer's criterion on the rows `m`, each floor's
    reading printed; None where none does."""
    chosen = None
    for i, x in enumerate(FLOORS[layer]):
        if layer == "pressing":
            p = np.percentile(m[:, i], SHARE)
            ok = p <= LIMIT[layer]
            print(f"floor {x}: pressure moved p{SHARE} {p:.4f}, max {m[:, i].max():.3f}")
        else:
            p = np.percentile(m[:, i], 100 - SHARE)
            ok = p >= LIMIT[layer]
            print(f"floor {x}: certainty held p{100 - SHARE} {p:.4f}, min {m[:, i].min():.3f}")
        chosen = x if ok else chosen
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("layer", choices=list(FLOORS))
    ap.add_argument("matches", nargs="*", type=int,
                    help="the matches to read; every match present by default, and only then is "
                         "the floor chosen written")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    ids = a.matches or match_ids()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=a.jobs)(delayed(rows_of)(a.layer, m) for m in ids)
    m = np.concatenate([p for _, p in parts])
    print(f"{a.layer}: {len(ids)} matches, {sum(n for n, _ in parts)} frames, every {STEP}th, "
          f"{len(m)} rows")
    chosen = choose(a.layer, m)
    print(f"the largest floor that meets the criterion: {chosen}")
    if a.matches:
        return
    if chosen is None:
        sys.exit("not written: no floor of the grid meets the criterion, so the layer keeps the "
                 "floor it had")
    print(f"written to {refits.set_floor(LAYER[a.layer], chosen)}")


if __name__ == "__main__":
    main()
