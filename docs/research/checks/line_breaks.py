"""The provider's line breaks against `trackviz.recompute`'s, on the completed passes of every
match.

The specification (pp. 12-17) fits a template to the defending team, makes a line of each of its
rows of two or more players, and breaks a line when the ball is behind it at the pass and beyond it
at the reception, through between its end players or around them. A model of its own then drops
the breaks it calls not relevant, from geometric features of the pass, and p. 17 names three:
around with a very high angle, through two defenders 30 m apart, and a very short pass. Here the
lines are rebuilt from the provider's `defensive_structure` on the tracking
(`recompute.defensive_lines`), the break is the written rule (`recompute.line_crossing`), and the
three filters are scored on a grid of thresholds (`recompute.line_break`). Each match is scored with
the thresholds that do best, by F1 on the provider's per-line flags, on the other matches, so the
fitted rule is judged on matches it never saw, beside the defaults `trackviz.recompute` takes from
the specification.

A pass is a player possession ending in a successful pass under an organised defence. It is played
at the possession's last frame and received when the targeted player's next possession starts; the
script prints how far that player stands from the provider's reception point. The per-line types
are empty on player possessions, so the type is checked on the furthest line broken, where the
provider gives it.

Run: python docs/research/checks/line_breaks.py --jobs 20
"""
import argparse
import itertools
import time
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from trackviz import cache, events, recompute
from trackviz.io import skillcorner as sc

AROUND_DEG = (30.0, 45.0, 60.0, 90.0, 180.0)
THROUGH_GAP_M = (15.0, 20.0, 25.0, 30.0, 40.0, np.inf)
MIN_PASS_M = (0.0, 5.0, 10.0, 15.0)
GRID = list(itertools.product(AROUND_DEG, THROUGH_GAP_M, MIN_PASS_M))


def completed_passes(ev: pd.DataFrame) -> pd.DataFrame:
    """Completed passes under an organised defence, with `rec`, the reception frame."""
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start")
    passes = pp[(pp.pass_outcome == "successful") & pp.organised_defense.fillna(False)]
    passes = passes.dropna(subset=["defensive_structure", "player_targeted_id", "frame_end"])
    starts = (pp[["frame_start", "player_id"]].astype(int)
              .rename(columns={"frame_start": "rec", "player_id": "player_targeted_id"})
              .sort_values("rec"))
    left = passes[["frame_end", "player_targeted_id"]].astype(int).reset_index()
    rec = pd.merge_asof(left.sort_values("frame_end"), starts, left_on="frame_end",
                        right_on="rec", by="player_targeted_id", direction="forward")
    return passes.assign(rec=rec.set_index("index").rec.reindex(passes.index)).dropna(
        subset=["rec"])


def pass_lines(mid: int) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per pass and line: the provider's flag, the written rule's crossing and the three
    features the filters read."""
    match = sc.read_match(mid)
    roster = match.roster.set_index("player_id")
    keepers = set(roster.index[roster.position == "GK"])
    passes = completed_passes(sc.read_events(mid))
    players = cache.load(mid, columns=["frame_id", "player_id", "x", "y", "team"])
    ball = cache.load(mid, "frames", columns=["frame_id", "ball_x", "ball_y"]).set_index("frame_id")
    need = set(passes.frame_end.astype(int)) | set(passes.rec.astype(int))
    at = dict(tuple(players[players.frame_id.isin(need)].groupby("frame_id")))

    reception = events.unmirror(pd.DataFrame({
        "x_start": passes.player_targeted_x_reception.to_numpy(),
        "y_start": passes.player_targeted_y_reception.to_numpy(),
        "attacking_side": passes.attacking_side.to_numpy()}))[["x_start", "y_start"]].to_numpy()
    tracked = players.set_index(["frame_id", "player_id"])[["x", "y"]].reindex(
        pd.MultiIndex.from_arrays([passes.rec.astype(int), passes.player_targeted_id.astype(int)]))
    offset = np.hypot(*(tracked.to_numpy(float) - reception).T)

    rows = []
    for r in passes.itertuples(index=False):
        fp, fr = int(r.frame_end), int(r.rec)
        if fp not in at or fr not in at:
            continue
        team = roster.team[r.player_id]
        at_pass = recompute.Scene.of(at[fp], team, r.attacking_side, keepers)
        at_rec = recompute.Scene.of(at[fr], team, r.attacking_side, keepers)
        s = events.sign(pd.Series([r.attacking_side]))[0]
        a, b = s * ball.loc[fp].to_numpy(float), s * ball.loc[fr].to_numpy(float)
        try:
            lines = recompute.defensive_lines(at_pass, r.defensive_structure)
        except ValueError:                           # a sending-off the template does not match
            continue
        d = b - a
        for name, ids in lines.items():
            if not np.isin(ids, at_rec.ids).all():
                continue
            kind, gap = recompute.line_crossing(ids, at_pass, at_rec, a, b)
            given = getattr(r, f"{name}_line_break")
            rows.append({"match": mid, "event": r.event_id, "line": name,
                         "given": pd.NA if pd.isna(given) else bool(given),
                         "furthest": r.furthest_line_break,
                         "furthest_type": r.furthest_line_break_type, "kind": kind, "gap": gap,
                         "length": np.hypot(*d), "angle": abs(np.degrees(np.arctan2(d[1], d[0]))),
                         "package": recompute.line_break(ids, at_pass, at_rec, a, b)})
    return pd.DataFrame(rows), offset[np.isfinite(offset)]


def kept(d: pd.DataFrame, around_deg: float, gap_m: float, min_m: float) -> pd.Series:
    """The break `recompute.line_break` returns with these thresholds, or None."""
    passes = np.where(d.kind == "through", d.gap <= gap_m, d.angle <= around_deg)
    return d.kind.where(d.kind.notna() & (d.length >= min_m) & passes)


def f1(given: pd.Series, broke: pd.Series) -> float:
    return 2 * (given & broke).sum() / (given.sum() + broke.sum())


def out_of_match(d: pd.DataFrame) -> tuple[pd.Series, Counter]:
    """Each match's breaks under the thresholds with the best F1 on the other matches."""
    x = d[d.given.notna()]
    given = x.given.astype(bool)
    broke = {c: kept(x, *c).notna() for c in GRID}
    pred, chosen = pd.Series(None, index=d.index, dtype=object), Counter()
    for m in d.match.unique():
        train = x.match != m
        best = max(GRID, key=lambda c: f1(given[train], broke[c][train]))
        chosen[best] += 1
        test = d.match == m
        pred[test] = kept(d[test], *best)
    return pred, chosen


def table(d: pd.DataFrame, rules: dict[str, pd.Series]) -> list[str]:
    """Per line and per pass: agreement, recall and precision of the provider's breaks, and F1."""
    out = ["| rule | last | second last | first | any line, per pass | F1 per line |",
           "|---|---|---|---|---|---|"]
    key = d.match.astype(str) + "/" + d.event
    for rule, kind in rules.items():
        broke, cells = kind.notna(), []
        for name in recompute.LINES:
            x = d.given.notna() & (d.line == name)
            g, m = d.given[x].astype(bool), broke[x]
            tp = (g & m).sum()
            cells.append(f"{(g == m).mean():.1%} / {tp / g.sum():.1%} / {tp / m.sum():.1%}")
        per = d.assign(m=broke, key=key).groupby("key").agg(
            g=("furthest", lambda s: s.notna().iloc[0]), m=("m", "any"))
        tp = (per.g & per.m).sum()
        cells.append(f"{(per.g == per.m).mean():.1%} / {tp / per.g.sum():.1%} / "
                     f"{tp / per.m.sum():.1%}")
        x = d.given.notna()
        cells.append(f"{f1(d.given[x].astype(bool), broke[x]):.3f}")
        out.append(f"| {rule} | " + " | ".join(cells) + " |")
    return out


def furthest(d: pd.DataFrame, kind: pd.Series) -> list[str]:
    """The furthest line broken and its type, where the provider and the rule both name one."""
    key = d.match.astype(str) + "/" + d.event
    rank = {n: i for i, n in enumerate(recompute.LINES)}
    mine = (d.assign(key=key, kind=kind)[kind.notna()].assign(r=lambda t: t.line.map(rank))
            .sort_values("r").drop_duplicates("key").set_index("key")[["line", "kind"]])
    given = (d.assign(key=key).drop_duplicates("key").set_index("key")
             [["furthest", "furthest_type"]].dropna())
    both = given.join(mine, how="inner")
    same = both[both.furthest == both.line]
    return [f"Furthest line broken: the provider names one on {len(given)} passes and the rule on "
            f"{len(mine)}; on the {len(both)} where both do, the same line on "
            f"{len(same) / len(both):.1%}, and the type agrees on "
            f"{(same.furthest_type == same.kind).mean():.1%} of those {len(same)}.", "",
            pd.crosstab(same.furthest_type, same.kind).to_string()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        got = Parallel(n_jobs=args.jobs)(delayed(pass_lines)(m) for m in sc.match_ids())
    d = pd.concat([g for g, _ in got], ignore_index=True)
    offset = np.concatenate([o for _, o in got])
    print(f"{d.assign(k=d.match.astype(str) + d.event).k.nunique()} completed passes; the "
          f"receiver sits a median {np.median(offset):.2f} m (90th percentile "
          f"{np.percentile(offset, 90):.2f} m) from the provider's reception point\n")
    package = kept(d, recompute.FORWARD_DEG, recompute.THROUGH_GAP_M, 0.0)
    assert package.fillna("").equals(d.package.fillna("")), "kept() disagrees with line_break"
    fitted, chosen = out_of_match(d)
    rules = {"written rule": kept(d, 180.0, np.inf, 0.0), "the package's defaults": package,
             "three filters, out of match": fitted}
    print("\n".join(table(d, rules)))
    print("\nagreement / recall / precision against the provider's flags. Thresholds chosen "
          "(around deg, through gap m, min pass m): "
          + "; ".join(f"{c} in {n} of {d.match.nunique()}" for c, n in chosen.most_common()))
    x = d[d.given.notna()]
    g, fwd = x.given.astype(bool), recompute.FORWARD_DEG
    print("\nF1 per line with around within 45 deg, one filter moved at a time: through gap "
          + ", ".join(f"{m:g} m {f1(g, kept(x, fwd, m, 0.0).notna()):.3f}" for m in THROUGH_GAP_M)
          + "; shortest pass " + ", ".join(f"{m:g} m {f1(g, kept(x, fwd, np.inf, m).notna()):.3f}"
                                          for m in MIN_PASS_M)
          + f". Through crossings wider than 30 m: {(d.gap > 30).sum()} of "
          f"{(d.kind == 'through').sum()}.")
    print("\n" + "\n".join(furthest(d, fitted)))
    print(f"\n{time.perf_counter() - t0:.1f} s")
