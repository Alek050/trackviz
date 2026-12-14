"""The passing options in view (`trackviz.player_view.OptionsInView`) on a match with body pose, at
the passing moment of every player possession that ends in a pass: how far the lattice a region
is averaged on moves each option's share, one twice as fine and one twice as coarse against the
layer's step; how far the share moves when the head and the shoulders come from the run, as they
do in a match without pose, against the measured ones, overall and by the passer's speed; and
the share of each option at one pass, by name. Exploratory, with no sheet.

    python docs/research/checks/options_in_view.py MATCH [FRAME]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from trackviz import layers, passing_options, player_view
from trackviz.scene import Scene

SPEEDS = (0.0, 0.5, 1.5, 3.0, np.inf)


def shares(ctx, **options) -> pd.Series:
    """Each option's share at the frame, by receiver; empty where the layer draws none."""
    (out,) = layers.run(layers.get("options_in_view", **options), ctx)
    return out.values if isinstance(out, layers.PerPlayer) else pd.Series(dtype=float)


def main() -> None:
    scene = Scene.load(int(sys.argv[1]))
    ev = scene.events
    ends = ev.loc[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass"),
                  "frame_end"].astype(int)
    ends = [f for f in ends if f in scene.frames.index]
    step = player_view.STEP_M
    rows, moments = [], 0
    pose_table = player_view.measured
    for f in ends:
        ctx = scene.at(f)
        now = shares(ctx)
        if now.empty:
            continue
        moments += 1
        fine, coarse = shares(ctx, step=step / 2), shares(ctx, step=step * 2)
        speed = player_view.inputs(ctx, player_view.passer(ctx, passing_options.live(ctx)))[2]
        # the pose's table emptied, so every head and shoulder comes from the run
        player_view.measured = lambda match_id: pd.DataFrame(
            columns=["head_angle", "shoulder_angle"])
        try:
            run = shares(ctx, estimated=True)
        finally:
            player_view.measured = pose_table
        for r in now.index:
            rows.append((f, r, now[r], fine[r], coarse[r], run[r], speed))
    d = pd.DataFrame(rows, columns=["frame", "receiver", "share", "fine", "coarse", "run",
                                    "speed"])
    print(f"{len(ends)} passes in match {sys.argv[1]}, {moments} with the passer's head measured "
          f"and options live, {len(d)} options\n")
    for label, col, s in (("twice as fine", "fine", step / 2), ("twice as coarse", "coarse",
                                                                 step * 2)):
        gap = (d[col] - d["share"]).abs()
        print(f"a lattice {label} ({s} m against {step} m): median {gap.median():.4f}, p99 "
              f"{gap.quantile(0.99):.4f}, max {gap.max():.4f}")
    gap = (d["run"] - d["share"]).abs()
    same = (d["run"] >= 0.5) == (d["share"] >= 0.5)
    print(f"\nthe head and shoulders from the run against the measured: median gap "
          f"{gap.median():.2f}, p90 {gap.quantile(0.9):.2f}; Spearman "
          f"{spearmanr(d['run'], d['share']).statistic:.3f}; on the same side of 0.5 on "
          f"{same.mean():.1%} (measured {(d['share'] >= 0.5).mean():.1%} in view, from the run "
          f"{(d['run'] >= 0.5).mean():.1%})")
    for lo, hi in zip(SPEEDS[:-1], SPEEDS[1:]):
        b = (d["speed"] >= lo) & (d["speed"] < hi)
        print(f"  passer at {lo:g} to {hi:g} m/s: {b.sum()} options, median gap "
              f"{gap[b].median():.2f}, same side {same[b].mean():.1%}")
    if len(sys.argv) > 2:
        ctx = scene.at(int(sys.argv[2]))
        names = scene.match.roster.set_index("player_id")["short_name"]
        print(f"\nat frame {sys.argv[2]}: " + ", ".join(
            f"{names[r]} {v:.0%}" for r, v in shares(ctx).items()))


if __name__ == "__main__":
    main()
