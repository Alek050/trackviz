"""Narizuka et al. 2026's pressure on the ball carrier, the opponents' minimum arrival time, on the
player possessions of every match (`trackviz.pressure`).

Each possession gets the pressure at its start and at the ball's release, its first and last
frames, from the tracked positions and the causal velocities; goalkeepers' possessions are left out,
as in the paper. Checked here: that the pressure builds while the carrier keeps the ball, as the
paper finds on the J1 League (the arrival time falls by a mean of 0.276 s, standard deviation
0.400 s); whether it ranks with the provider's own five-level pressure; and whether passes released
under more of it are lost more often and possessions started under more of it carry the ball less
far, as the paper finds. The provider's pressure is its model's, defined only in the upstream
README and filled only on possessions.

Run: python docs/research/checks/arrival_pressure.py --jobs 20
"""
import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import spearmanr

from trackviz import cache, pressure
from trackviz.io import skillcorner as sc

COLUMNS = ["event_type", "player_id", "frame_start", "frame_end", "end_type", "pass_outcome",
           "x_start", "y_start", "x_end", "y_end", "overall_pressure_start_id",
           "overall_pressure_end_id"]
BINS = [0.0, 0.5, 0.75, 1.0, 1.5, np.inf]


def at_frames(players: pd.DataFrame, frames: np.ndarray, carriers: np.ndarray,
              team_of: pd.Series) -> np.ndarray:
    """The opponents' minimum arrival time at the carrier's spot, one per (frame, carrier)."""
    out = np.full(len(frames), np.nan)
    by_frame = players[players.frame_id.isin(frames)].groupby("frame_id")
    rows = {f: g for f, g in by_frame}
    for i, (f, c) in enumerate(zip(frames, carriers)):
        g = rows.get(f)
        if g is None or c not in g.player_id.to_numpy():
            continue
        spot = g.loc[g.player_id == c, ["x", "y"]].to_numpy(float)[0]
        opp = g[g.team != team_of[c]]
        v = opp[["vx_causal", "vy_causal"]].to_numpy(float)
        if np.isnan(v).any():
            continue
        out[i] = np.nanmin(pressure.arrival_times(opp[["x", "y"]].to_numpy(float), v, spot))
    return out


def possessions(mid: int) -> pd.DataFrame:
    """Each outfield possession: the pressure at its start and at its release, and what followed."""
    match = sc.read_match(mid)
    roster = match.roster.set_index("player_id")
    ev = sc.read_events(mid, columns=COLUMNS)
    pp = ev[(ev.event_type == "player_possession")].dropna(subset=["frame_start", "frame_end"])
    pp = pp[roster.position.reindex(pp.player_id).to_numpy() != "GK"]
    players = cache.load(mid, columns=["frame_id", "player_id", "team", "x", "y", "vx_causal",
                                       "vy_causal"])
    carriers = pp.player_id.to_numpy(int)

    def to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
        return np.hypot(match.pitch_length / 2 - x, y)   # event coordinates attack +x

    return pd.DataFrame({
        "match": mid,
        "tau_get": at_frames(players, pp.frame_start.to_numpy(int), carriers, roster.team),
        "tau_rel": at_frames(players, pp.frame_end.to_numpy(int), carriers, roster.team),
        "held": (pp.frame_end > pp.frame_start).to_numpy(),
        "is_pass": (pp.end_type == "pass").to_numpy(),
        "lost": (pp.pass_outcome != "successful").to_numpy(),
        "progress": (to_goal(pp.x_start, pp.y_start) - to_goal(pp.x_end, pp.y_end)).to_numpy(),
        "provider_start": pp.overall_pressure_start_id.to_numpy(float),
        "provider_end": pp.overall_pressure_end_id.to_numpy(float)})


def report(d: pd.DataFrame) -> list[str]:
    held = d[d.held].dropna(subset=["tau_get", "tau_rel"])
    fall = held.tau_get - held.tau_rel
    out = [f"{len(d)} outfield possessions, {d.tau_get.notna().sum()} with the pressure at the "
           f"start and {d.tau_rel.notna().sum()} at the release.",
           f"Held for more than one frame ({len(held)}): the arrival time falls by a mean of "
           f"{fall.mean():.3f} s, standard deviation {fall.std():.3f} s (paper: 0.276, 0.400)."]
    for moment in ("start", "end"):
        tau = d["tau_get" if moment == "start" else "tau_rel"]
        x = d.assign(tau=tau).dropna(subset=["tau", f"provider_{moment}"])
        rho = spearmanr(x.tau, x[f"provider_{moment}"]).statistic
        med = x.groupby(f"provider_{moment}").tau.median()
        out.append(f"Against the provider's pressure at the {moment} ({len(x)}): Spearman "
                   f"{rho:.3f}; median arrival time by its level 1-5: "
                   + ", ".join(f"{v:.2f} s" for v in med))
    passes = d[d.is_pass].dropna(subset=["tau_rel"])
    kinds = {"possession plays": passes[passes.held], "direct plays": passes[~passes.held]}
    cut = {k: p.groupby(pd.cut(p.tau_rel, BINS, right=False), observed=True).lost
           for k, p in kinds.items()}
    out += ["", f"Passes ({len(passes)}), share lost by arrival time at the release, held for more "
            "than a frame or played first time as the paper splits them:", "",
            "| arrival time | possession plays | lost | direct plays | lost |",
            "|---|---|---|---|---|"]
    after_hold, first_time = cut["possession plays"], cut["direct plays"]
    out += [f"| {b} | {n1} | {r1:.1%} | {n2} | {r2:.1%} |" for b, n1, r1, n2, r2 in zip(
        after_hold.size().index, after_hold.size(), after_hold.mean(),
        first_time.size().reindex(after_hold.size().index),
        first_time.mean().reindex(after_hold.size().index))]
    prog = d[d.held].dropna(subset=["tau_get", "progress"])
    by = prog.groupby(pd.cut(prog.tau_get, BINS, right=False), observed=True).progress
    out += ["", f"Possessions held ({len(prog)}), ball carried towards goal by arrival time at "
            "the start:", "", "| arrival time | possessions | mean progress | share over 3 m |",
            "|---|---|---|---|"]
    out += [f"| {b} | {n} | {m:.2f} m | {s:.1%} |" for b, n, m, s in
            zip(by.size().index, by.size(), by.mean(), by.apply(lambda s: (s > 3).mean()))]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        d = pd.concat(Parallel(n_jobs=args.jobs)(delayed(possessions)(m) for m in sc.match_ids()),
                      ignore_index=True)
    print("\n".join(report(d)))
    print(f"\n{time.perf_counter() - t0:.1f} s")
