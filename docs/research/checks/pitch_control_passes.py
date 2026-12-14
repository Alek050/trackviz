"""Wu & Swartz's validation protocol for pitch control, run on databallpy's model over the passes of
every match.

The protocol (Wu & Swartz 2025, Computational Statistics 40(4), section 4.2) reads, at the moment
of each pass, which team controls the pass's destination, and checks it against the team that got
the ball. Here:

- a pass is a player possession ending in a pass, successful or unsuccessful, whose next player
  possession starts in the same period, not from a restart, and at most GAP_S later; past that the
  count of passes barely falls with the gap, so those are not balls in flight;
- the team that got the ball is that next possession's, and the destination is where its player
  stood when it started;
- the surface is databallpy's at the passer's last frame, on a one-metre grid, read at the cell
  nearest the destination, an off-pitch destination at the edge.

Velocities are the package's Savitzky-Golay filter evaluated at the last frame of its window,
because the centred one reads half a second past the pass, when the receiver is already running at
the ball. A pass where some player has no velocity, with less than a window of track before it or a
speed past the limit, is left out. The centred velocities, the ones the package draws, are scored
as well, to show what that half second adds.

databallpy 0.8.1 returns sigmoid(away - home) (`pitch_control.py:318`), so the passing team's
control P is 1 - value when it plays at home. The paper's "neither team" class comes from its own
tolerance on arrival times; for a probability the analogue is a band of margin |P - 0.5|, set here
to leave the paper's share of passes undecided. Its Table 2 is printed alongside, with the base
rate its 91% leaves out.

Run: python docs/research/checks/pitch_control_passes.py --jobs 20
"""
import argparse
import time

import numpy as np
import pandas as pd
from databallpy.features.pitch_control import get_pitch_control_single_frame
from joblib import Parallel, delayed, parallel_config
from scipy.stats import mannwhitneyu

from trackviz import cache
from trackviz.io import Match
from trackviz.io import skillcorner as sc

GAP_S = 10.0
OUTCOMES = ("successful", "unsuccessful")
EVENT_COLUMNS = ["event_type", "period", "team_id", "player_id", "frame_start", "frame_end",
                 "end_type", "pass_outcome", "game_interruption_before"]
PLAYER_COLUMNS = ["frame_id", "period", "player_id", "team", "x", "y", "vx", "vy", "vx_causal",
                  "vy_causal"]
# Wu & Swartz 2025, Table 2, from the counts its text gives: who controls the destination, against
# passes the passing team got and passes the opponent got.
PAPER = {"passing team": (5275, 476), "opponent": (81, 55), "neither": (1470, 544)}
VELOCITIES = {"causal": ("vx_causal", "vy_causal"), "centred, as drawn": ("vx", "vy")}


def control(at: pd.DataFrame, ball: pd.Series, velocity: tuple[str, str], match: Match,
            destination: np.ndarray) -> float:
    """databallpy's value at the grid cell nearest `destination`: near 1 is away control."""
    vx, vy = velocity
    frame = {f"{r.team}_{r.player_id}_{k}": v
             for r in at.itertuples(index=False)
             for k, v in (("x", r.x), ("y", r.y), ("vx", getattr(r, vx)), ("vy", getattr(r, vy)))}
    frame |= {"ball_x": ball.ball_x, "ball_y": ball.ball_y}
    length, width = match.pitch_length, match.pitch_width
    nx, ny = round(length) + 1, round(width) + 1          # one-metre cells, edges included
    surface = get_pitch_control_single_frame(pd.Series(frame, dtype=float), [length, width],
                                             n_x_bins=nx, n_y_bins=ny)
    ix = int(np.clip(np.rint(destination[0] + length / 2), 0, nx - 1))
    iy = int(np.clip(np.rint(destination[1] + width / 2), 0, ny - 1))
    return float(surface[iy, ix])


def match_passes(match_id: int) -> pd.DataFrame:
    """Every pass of one match: why it is left out, or who got the ball and the passing team's
    control of the destination under each velocity."""
    match = sc.read_match(match_id)
    ev = sc.read_events(match_id, columns=EVENT_COLUMNS)
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start", kind="stable")
    nxt = pp.shift(-1)
    is_pass = pp.end_type == "pass"
    pp, nxt = pp[is_pass], nxt[is_pass]
    left_out = np.select(
        [~pp.pass_outcome.isin(OUTCOMES), nxt.period != pp.period,
         nxt.game_interruption_before.notna(), (nxt.frame_start - pp.frame_end) / sc.FPS > GAP_S],
        ["pass_outcome neither successful nor unsuccessful", "no next possession in the period",
         "next possession from a restart", f"next possession more than {GAP_S:.0f} s later"],
        default="")
    out = pd.DataFrame({"match_id": match_id, "frame_id": pp.frame_end.to_numpy(),
                        "home": (pp.team_id == match.team_ids["home"]).to_numpy(),
                        "received": (nxt.team_id == pp.team_id).to_numpy(),
                        "successful": (pp.pass_outcome == "successful").to_numpy(),
                        "left_out": left_out})
    for name in VELOCITIES:
        out[name] = np.nan

    players = cache.load(match_id, columns=PLAYER_COLUMNS)
    ball = cache.load(match_id, "frames", columns=["frame_id", "ball_x", "ball_y"])
    ball = ball.set_index("frame_id")
    scored = np.flatnonzero(left_out == "")
    at_frame = dict(tuple(players[players.frame_id.isin(out.frame_id.iloc[scored])]
                          .groupby("frame_id")))
    position = players.set_index(["frame_id", "player_id"])[["x", "y"]]
    for i in scored:
        at = at_frame.get(out.frame_id.iat[i])
        where = (int(nxt.frame_start.iat[i]), int(nxt.player_id.iat[i]))
        if at is None or where not in position.index:
            out.loc[i, "left_out"] = "frame not in the tracking"
        elif at[["vx", "vy", "vx_causal", "vy_causal"]].isna().any(axis=None):
            out.loc[i, "left_out"] = "a player without a velocity"
        else:
            destination = position.loc[where].to_numpy(float)
            for name, velocity in VELOCITIES.items():
                value = control(at, ball.loc[out.frame_id.iat[i]], velocity, match, destination)
                out.loc[i, name] = 1 - value if out.home.iat[i] else value
    return out


def skill(p: pd.Series, got: pd.Series) -> dict:
    """AUC, accuracy at 0.5, base rate and Brier skill against always forecasting the base rate."""
    base = got.mean()
    brier = ((p - got) ** 2).mean()
    auc = mannwhitneyu(p[got], p[~got]).statistic / (got.sum() * (~got).sum())
    return {"AUC": auc, "accuracy": ((p >= 0.5) == got).mean(), "base rate": base,
            "Brier": brier, "Brier skill": 1 - brier / (base * (1 - base))}


def report(passes: pd.DataFrame) -> None:
    kept = passes[passes.left_out == ""]
    got, p = kept.received, kept["causal"]
    print("## Passes\n")
    print(f"| | passes |\n|---|---:|\n| every pass | {len(passes):,} |")
    for reason, n in passes.left_out[passes.left_out != ""].value_counts().items():
        print(f"| left out: {reason} | {n:,} |")
    print(f"| scored | {len(kept):,} |\n")
    print(f"The team that got the ball agrees with pass_outcome on "
          f"{(kept.received == kept.successful).mean():.1%} of the scored passes.\n")

    print("## The passing team's control P of the destination, against the team that got it\n")
    print("| velocities | AUC | accuracy at 0.5 | base rate | Brier | Brier skill |")
    print("|---|---:|---:|---:|---:|---:|")
    forecasts = {name: kept[name] for name in VELOCITIES}
    forecasts["causal, read as its docstring says"] = 1 - p
    for name, q in forecasts.items():
        s = skill(q, got)
        print(f"| {name} | {s['AUC']:.3f} | {s['accuracy']:.1%} | {s['base rate']:.1%} | "
              f"{s['Brier']:.3f} | {s['Brier skill']:+.3f} |")

    margin = np.abs(p - 0.5)
    share = sum(PAPER["neither"]) / sum(map(sum, PAPER.values()))
    band = np.quantile(margin, share)
    decided = margin >= band
    cells = {"passing team": decided & (p >= 0.5), "opponent": decided & (p < 0.5),
             "neither": ~decided}
    print(f"\n## Table 2 of the paper, causal, with margin |P - 0.5| < {band:.3f} as its "
          f"\"neither\" ({share:.1%} of passes, the paper's share)\n")
    print("| destination controlled by | here: got it | here: lost it | paper: got it "
          "| paper: lost it |\n|---|---:|---:|---:|---:|")
    for name, cell in cells.items():
        print(f"| {name} | {got[cell].sum():,} | {(~got[cell]).sum():,} | "
              f"{PAPER[name][0]:,} | {PAPER[name][1]:,} |")
    right = got[cells["passing team"]].sum() + (~got[cells["opponent"]]).sum()
    paper_decided = sum(PAPER["passing team"]) + sum(PAPER["opponent"])
    paper_right = PAPER["passing team"][0] + PAPER["opponent"][1]
    paper_got = PAPER["passing team"][0] + PAPER["opponent"][0]
    print(f"| accuracy on the decided | {right / decided.sum():.1%} | | "
          f"{paper_right / paper_decided:.1%} | |")
    print(f"| base rate on the decided | {got[decided].mean():.1%} | | "
          f"{paper_got / paper_decided:.1%} | |")

    print("\n## Accuracy against coverage, causal\n")
    print("| undecided | decided | accuracy | base rate on the decided |\n|---|---:|---:|---:|")
    for m in (0.0, 0.1, 0.2, 0.3, 0.4):
        d = margin >= m
        label = "none" if m == 0 else f"margin < {m:.1f}"
        print(f"| {label} | {d.mean():.1%} | {((p[d] >= 0.5) == got[d]).mean():.1%} | "
              f"{got[d].mean():.1%} |")

    print("\n## Calibration, causal\n")
    print("| P | passes | mean P | got it |\n|---|---:|---:|---:|")
    edges = np.linspace(0, 1, 11)
    labels = [f"{a:.1f} to {b:.1f}" for a, b in zip(edges[:-1], edges[1:])]
    bins = pd.cut(p, edges, labels=labels, include_lowest=True)
    for label, g in kept.groupby(bins, observed=True):
        print(f"| {label} | {len(g):,} | {g['causal'].mean():.3f} | {g.received.mean():.1%} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wu & Swartz's protocol on databallpy's pitch "
                                                 "control over the passes of every match.")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=args.jobs)(delayed(match_passes)(m) for m in sc.match_ids())
    report(pd.concat(parts, ignore_index=True))
    print(f"\n{time.perf_counter() - t0:.0f} s with {args.jobs} jobs")


if __name__ == "__main__":
    main()
