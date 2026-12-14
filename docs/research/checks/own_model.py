"""The model of one's own, drawn with trackviz from a package outside it: the toy xRegain of
tests/plugins/xregain, the test case of a plugin, at a counter-press of 1996435, its standard
figure in a window of the pitch round the ghost positions, as the slide zooms on its counter-press
(`--whole` for the whole pitch), in the four themes, near and far, and beside the figure it
rebuilds, Performance Insights 26's "Why the counter-press failed". It reads that photo from
docs/research/viz_refs/, kept out of git, and leaves the comparison out where it is missing.

The frame is the start of the counter-press engagement whose ghost positions, among those the
presser reaches more likely than not, move the pressure on the new carrier furthest both ways: the
largest of the smaller of its largest rise and its largest fall. The layer is the package's own
class, imported from its folder; tests/test_layers.py draws it through its entry point.

    python docs/research/checks/own_model.py --out DIR
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import PIL.Image  # noqa: E402

from trackviz import style  # noqa: E402
from trackviz.scene import Scene  # noqa: E402
from trackviz.viz import Theme, canvas  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "plugins" / "xregain"))
import trackviz_xregain as xr  # noqa: E402

MATCH = 1996435
MARGIN_M = 8.0          # set by eye: the pitch kept round the ghost positions, for context
SLIDE =ROOT / "docs/research/viz_refs/pitch-tracking_hpi26_counter-press-ghosts.png"


def pick(scene: Scene) -> tuple[int, float]:
    """The counter-press start whose reachable ghosts rise and fall furthest, and that reach."""
    ev = scene.events
    cp = ev[(ev["event_type"] == "on_ball_engagement")
            & (ev["event_subtype"] == "counter_press")]
    best = (-1, -1.0)
    for t in sorted(set(cp["frame_start"].astype(int))):
        ctx = scene.at(t)
        found = xr.engagement(ctx)
        grid = None if found is None else xr.ghosts(ctx, *found)
        if grid is None:
            continue
        _, _, reach, delta = grid
        near = delta[np.isfinite(delta) & (reach >= xr.REACHABLE)]
        both = min(-near.min(), near.max()) if len(near) else -1.0
        if both > best[1]:
            best = (t, float(both))
    if best[0] < 0:
        raise ValueError(f"match {MATCH} has no counter-press with a ghost he reaches")
    return best


def window(scene: Scene, frame: int) -> tuple[float, float, float, float]:
    """The box of the pitch the figure zooms on, as the slide zooms on its counter-press: the
    ghost positions drawn and the two players, MARGIN_M round them, widened to the pitch's own
    proportions, so it fills the box the whole pitch takes in the figure."""
    ctx = scene.at(frame)
    presser, carrier = xr.engagement(ctx)
    x, y, _, delta = xr.ghosts(ctx, presser, carrier)
    gx, gy = np.meshgrid(x, y)
    at = ctx.players.set_index("player_id").loc[[presser, carrier], ["x", "y"]].to_numpy(float)
    xs = np.r_[gx[np.isfinite(delta)], at[:, 0]]
    ys = np.r_[gy[np.isfinite(delta)], at[:, 1]]
    y0, y1 = ys.min() - MARGIN_M, ys.max() + MARGIN_M
    wide = max(np.ptp(xs) + 2 * MARGIN_M,
               (y1 - y0) * ctx.match.pitch_length / ctx.match.pitch_width)
    middle = (xs.min() + xs.max()) / 2
    return middle - wide / 2, middle + wide / 2, y0, y1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="a folder for the figures")
    ap.add_argument("--frame", type=int, help="a counter-press frame instead of the one picked")
    ap.add_argument("--whole", action="store_true", help="the whole pitch, not a window of it")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = Scene.load(MATCH)
    frame = args.frame
    if frame is None:
        frame, both = pick(scene)
        print(f"picked frame {frame}: its reachable ghosts move the pressure {both:+.3f} both ways")
    box = None if args.whole else window(scene, frame)
    for name in style.PRESETS:
        for mode in ("dark", "light"):
            c = canvas.figure(scene, frame, [xr.CounterPress()], legend="side",
                              theme=Theme.preset(name, mode), window=box)
            path = c.save(args.out / f"xregain-{name}-{mode}.png")
            plt.close(c.fig)
            img = PIL.Image.open(path)
            img.resize((img.width // 4, img.height // 4), PIL.Image.LANCZOS).save(
                args.out / f"xregain-{name}-{mode}-far.png")
            print(path)
    if SLIDE.exists():
        ours = PIL.Image.open(args.out / "xregain-skillcorner-light.png").convert("RGB")
        ref = PIL.Image.open(SLIDE).convert("RGB")
        ref = ref.resize((round(ref.width * ours.height / ref.height), ours.height))
        both = PIL.Image.new("RGB", (ref.width + ours.width, ours.height), "white")
        both.paste(ref, (0, 0))
        both.paste(ours, (ref.width, 0))
        both.save(args.out / "xregain-beside-reference.png")
        print(args.out / "xregain-beside-reference.png")


if __name__ == "__main__":
    main()
