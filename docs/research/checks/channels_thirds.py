"""Where the provider's grid of five channels and three thirds falls, on every match in `data/`.

Each dynamic event names the channel and the third it starts and ends in (`channel_start`,
`third_start` and their `_end`), on coordinates mirrored so the row's team attacks +x. This labels
every start and end by a candidate grid and counts the positions it labels as the provider does:
the channels split at the goal area's and the penalty area's sides, mplsoccer's `six_yard_top` and
`penalty_area_top` (Law 1), the left ones on +y; and the thirds at a sixth of the match's own
length either side of halfway, or at 17.5 m whatever the length, which only the 104 and 106 m
pitches tell apart. It prints each match's split between the middle third and the others, and the
positions labelled otherwise. The 2D grid (`trackviz.viz.pitch`) draws the grid that agrees.

    python docs/research/checks/channels_thirds.py [--figure PNG]
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mplsoccer import Pitch

from trackviz.io.skillcorner import match_ids, read_events, read_match

COLUMNS = ["x", "y", "channel", "third"]


def one(match_id: int) -> pd.DataFrame:
    """The match's event starts and ends with the provider's labels and its pitch's size."""
    m = read_match(match_id)
    ev = read_events(match_id, columns=[f"{c}_{s}" for s in ("start", "end") for c in COLUMNS])
    both = [ev[[f"{c}_{s}" for c in COLUMNS]].set_axis(COLUMNS, axis=1) for s in ("start", "end")]
    return pd.concat(both).dropna().assign(match=match_id, length=m.pitch_length)


def channels(y: np.ndarray, inner: float, outer: float) -> np.ndarray:
    """Each lateral position's channel by the grid, the provider's names, its edges central."""
    side = np.where(y > 0, "left", "right")
    a = np.abs(y)
    return np.where(a <= inner, "center", np.where(a <= outer, np.char.add("half_space_", side),
                                                   np.char.add("wide_", side)))


def thirds(x: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Each position along the pitch's third, mirrored for the attacking team, its edges middle."""
    return np.where(np.abs(x) <= cut, "middle_third",
                    np.where(x > 0, "attacking_third", "defensive_third"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", help="a PNG of the positions by their labels and the grid")
    args = ap.parse_args()
    df = pd.concat(Parallel(n_jobs=-1)(delayed(one)(m) for m in match_ids()), ignore_index=True)
    dim = Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68).dim
    inner, outer = dim.six_yard_top, dim.penalty_area_top
    x, y = df["x"].to_numpy(float), df["y"].to_numpy(float)
    df["by_boxes"] = channels(y, inner, outer) == df["channel"].to_numpy(str)
    df["by_sixth"] = thirds(x, df["length"].to_numpy(float) / 6) == df["third"].to_numpy(str)
    df["by_17_5"] = thirds(x, np.full(len(df), 17.5)) == df["third"].to_numpy(str)
    table = df.groupby("length").agg(matches=("match", "nunique"), positions=("x", "size"),
                                     channels_by_boxes=("by_boxes", "mean"),
                                     thirds_by_sixth=("by_sixth", "mean"),
                                     thirds_by_17_5=("by_17_5", "mean"))
    print(f"channels at |y| {inner} and {outer} m; thirds at length / 6 or at 17.5 m")
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))
    for name, col in (("channels by the boxes", "by_boxes"), ("thirds at a sixth", "by_sixth"),
                      ("thirds at 17.5 m", "by_17_5")):
        print(f"{name}: {int((~df[col]).sum())} of {len(df):,} positions labelled otherwise")
    df["ax"] = df["x"].abs()
    middle = df["third"] == "middle_third"
    cuts = pd.concat([df.groupby("match")["length"].first(),
                      df[middle].groupby("match")["ax"].max().rename("middle_to"),
                      df[~middle].groupby("match")["ax"].min().rename("outer_from")], axis=1)
    print("each match's split between the middle third and the others, against a sixth:")
    print(cuts.assign(sixth=cuts["length"] / 6).sort_values(["length", "middle_to"]).to_string(
        float_format=lambda v: f"{v:.3f}"))
    if args.figure:
        figure(df, inner, outer, args.figure)


def figure(df: pd.DataFrame, inner: float, outer: float, path: str) -> None:
    """Every position by its provider label, the channels across the pitch and the thirds along
    it for each length, with the grid's lines and the 17.5 m alternative dashed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lengths = sorted(df["length"].unique())
    fig, axes = plt.subplots(1, 1 + len(lengths), figsize=(5 + 4.5 * len(lengths), 4.5))
    for label, part in df.groupby("channel"):
        axes[0].scatter(part["x"], part["y"], s=1, alpha=0.3, label=label)
    for v in (-outer, -inner, inner, outer):
        axes[0].axhline(v, color="k", lw=0.8)
    axes[0].set(title="Channels, every match", xlabel="x (m)", ylabel="y (m)")
    axes[0].legend(markerscale=8, fontsize=7)
    for ax, length in zip(axes[1:], lengths):
        part = df[df["length"] == length]
        for label, p in part.groupby("third"):
            ax.scatter(p["x"], p["y"], s=1, alpha=0.3, label=label)
        for v in (-length / 6, length / 6):
            ax.axvline(v, color="k", lw=0.8)
        for v in (-17.5, 17.5):
            ax.axvline(v, color="k", lw=0.8, ls="--")
        ax.set(title=f"Thirds, {length:g} m pitches", xlabel="x (m)", xlim=(-25, 25))
        ax.legend(markerscale=8, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
