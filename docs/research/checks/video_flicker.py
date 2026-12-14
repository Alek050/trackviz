"""How much each field of the package flickers over a passage of the video, before and after it is
smoothed in time (`trackviz.viz.video.smooth`), and what the smoothing costs on a tracked frame.

A cell flickers on tracked frame t when its value turns between t-1, t and t+1 and its colour over
the stage moves more than 1 CIEDE2000 unit, about one just-noticeable difference, on both steps.
The measure is the share of the pitch's cells that flicker on a frame, its median and 95th
percentile over the passage's frames; the cost of a smoothing is the CIEDE2000 difference on each
tracked frame between the colour it draws and the model's. A colour is the one
`trackviz.viz.surface` draws a cell's value in over the stage, its floor and a cut shade included,
from the map's 256 levels, which matplotlib draws. A field whose top the layer sets frame by frame
is read with that top ("own") and with the passage's largest, as the video holds it ("held").
The rule, set before the first run: the shortest smoothing that keeps the 95th percentile of
flicker at 1% of the cells or under with its cost's at 1 or under, in dark and light; none where
none is needed; where none meets it, the model as it is. A front that crosses a cell within one
frame counts as flicker too, which overstates it for a field that moves fast.

    python docs/research/checks/video_flicker.py [--figure PNG]

Its output is docs/research/checks/video_flicker.txt.
"""
import argparse
import time

import numpy as np

from trackviz import layers, style
from trackviz.kitcolours import match_kits
from trackviz.layers import Surface, run
from trackviz.scene import Scene
from trackviz.viz import Theme, surface, video

MATCH, FIRST, LAST = 1996435, 28063, 28213          # the window of frame 28163, 2H 45:03-45:18
WINDOWS = (5, 7, 9)
FLICKER, COST = 0.01, 1.0                            # the rule's bounds on their 95th percentiles
# the fields, OBSO on the package's location xG, since with none it draws nothing, and the
# vision's twice: from the player its layer picks on each frame, and from one player held, Léo
# Sena, the one who carries the ball longest in the passage
FIELDS = {"pitch_control": ("pitch_control", {}),
          "accessible_space": ("accessible_space", {}),
          "dangerous_space": ("accessible_space", {"dangerous": True}),
          "obso": ("obso", {}),
          "vision": ("vision", {"cells": 1.0}),
          "vision, one player": ("vision", {"cells": 1.0, "player": 28293})}


def levels(values: np.ndarray, shade: np.ndarray | None, field: Surface, top) -> np.ndarray:
    """Where each cell falls on its map in [0, 1], as `surface.draw` maps it: the floor moves the
    map's 0 down and a cut shade lowers the level; NaN draws nothing."""
    low = -field.floor / (1 - field.floor) * top
    g = (values - low) / (top - low)
    if shade is not None and field.shade_style == "cut":
        g = g * (1 - shade)
    return np.clip(g, 0, 1)


def lab(g: np.ndarray, table: np.ndarray, stage: np.ndarray) -> np.ndarray:
    """CIELAB of each level as drawn over the stage, nothing where it is NaN."""
    idx = np.clip(np.round(np.nan_to_num(g) * (len(table) - 1)), 0, len(table) - 1).astype(int)
    rgba = table[idx]
    a = np.where(np.isnan(g), 0.0, rgba[..., 3])[..., None]
    rgb = a * rgba[..., :3] + (1 - a) * stage
    return style.lab_rgb(rgb.reshape(-1, 3)).reshape(*g.shape, 3)


def measure(g: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of colours `g` as CIELAB, frame by frame: each cell's step from one frame to the next, and
    its cost against the model's colours `real`."""
    return style.ciede2000(g[1:], g[:-1]), style.ciede2000(g, real)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--figure")
    args = p.parse_args()
    scene = Scene.load(MATCH)
    margin = max(WINDOWS) // 2
    frames = list(range(FIRST - margin, LAST + margin + 1))
    inside = slice(margin, len(frames) - margin)
    print(f"match {MATCH}, frames {FIRST}-{LAST} ({scene.clock(FIRST)} to {scene.clock(LAST)}), "
          f"{LAST - FIRST + 1} tracked frames, {margin} read either side for the smoothing")
    from trackviz import events
    from trackviz.player_view import observer
    seen = [observer(scene.at(f), None) for f in range(FIRST, LAST + 1)]
    carried = [events.carrier(scene.at(f).events) for f in range(FIRST, LAST + 1)]
    turns = sum(a != b for a, b in zip(seen, seen[1:]))
    print(f"the vision's own observer, the carrier or else the player nearest the ball: "
          f"{turns} changes over the passage among {len(set(seen) - {None})} players; nobody "
          f"carries the ball on {carried.count(None)} frames, and Léo Sena (28293) on "
          f"{carried.count(28293)}")
    from trackviz.annealing import package_xg
    curves, chosen = {}, {}
    for name, (layer, opts) in FIELDS.items():
        lay = layers.get(layer, **(opts | ({"xg": package_xg()} if layer == "obso" else {})))
        t = time.perf_counter()
        got = [next((o for o in run(lay, scene.at(f)) if isinstance(o, Surface)), None)
               for f in frames]
        cost = (time.perf_counter() - t) / len(frames)
        ref = next(o for o in got if o is not None)
        shape = np.shape(ref.values)
        v = np.stack([np.asarray(o.values, float) if o is not None else np.full(shape, np.nan)
                      for o in got])
        sh = (np.stack([np.asarray(o.shade, float) if o is not None and o.shade is not None
                        else np.zeros(shape) for o in got]) if ref.shade is not None else None)
        given = np.array([o.vmax if o is not None and o.vmax is not None else np.nan
                          for o in got])
        varies = np.isfinite(given).any() and np.nanmax(given) > np.nanmin(given)
        scales = {"own": np.nan_to_num(given, nan=1.0)[:, None, None]}
        if varies:
            scales["held"] = float(np.nanmax(given[inside]))
        print(f"\n{name}: {cost * 1e3:.1f} ms a frame on {shape[1]} x {shape[0]} cells; top "
              + (f"per frame, {np.nanmin(given[inside]):.4g} to {scales['held']:.4g}" if varies
                 else "fixed"))
        for mode in ("dark", "light"):
            theme = Theme.preset("trackviz", mode)
            kits = match_kits(scene.match.sheet, style.avoid(theme.palette))
            table = surface.table(ref, kits, theme, "stage")
            stage = style.srgb([theme.palette.stage])[0]
            for scale, top in scales.items():
                real = lab(levels(v, sh, ref, top)[inside], table, stage)
                passed = []
                for window in (0, *WINDOWS):
                    s = video.smooth(v, window) if window else v
                    ss = (sh if not window or sh is None
                          else np.clip(video.smooth(sh, window), 0, 1))
                    g = levels(s, ss, ref, top)[inside]
                    step, dev = measure(lab(g, table, stage), real)
                    d = np.diff(np.nan_to_num(g, nan=-1.0), axis=0)
                    turn = (d[:-1] * d[1:] < 0) & (step[:-1] > 1) & (step[1:] > 1)
                    share = turn.reshape(len(turn), -1).mean(axis=1)
                    p95, c95 = np.quantile(share, 0.95), np.quantile(dev, 0.95)
                    if p95 <= FLICKER and c95 <= COST:
                        passed.append(window)
                    label = f"SG {window}" if window else "none"
                    worst = FIRST + 1 + int(share.argmax())
                    print(f"  {mode:5} {scale:4} {label:5}: flicker median {np.median(share):.2%}"
                          f", p95 {p95:.2%}, max {share.max():.2%} on {worst}; cost p95 "
                          f"{c95:.2f}, over 1 on {np.mean(dev > 1):.2%} of cells, max "
                          f"{dev.max():.1f}")
                    if mode == "dark" and window in (0, 5):
                        curves[name, scale, label] = share
                chosen[name, mode, scale] = (passed[0] if passed else None)
    print("\nBy the rule, the smoothing each field takes (None: none meets it, the model as it is;"
          " 0: none needed):")
    for (name, mode, scale), window in chosen.items():
        print(f"  {name}, {mode}, {scale} top: {window}")
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(FIELDS), 1, figsize=(11, 2.4 * len(FIELDS)), sharex=True)
        for ax, name in zip(axes, FIELDS):
            for (n, scale, label), share in curves.items():
                if n == name:
                    ax.plot(np.arange(FIRST + 1, LAST), share * 100, label=f"{scale} top, {label}")
            ax.set_title(f"{name}: cells that flicker per frame, dark (%)", fontsize=9)
            ax.legend(fontsize=7)
        axes[-1].set_xlabel("frame")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=100)


if __name__ == "__main__":
    main()
