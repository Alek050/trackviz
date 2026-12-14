"""The vision field's look, the figures it was decided on: its grid's resolution, its floor of
opacity inside the field of view, how what the other players hide is drawn, and the colour of its
meaning, what a model points at without taking a side ("focus").

`--out DIR` draws the vision's standard figure at frame 28184 of 1996435, the frame its tests read,
in both presets and both modes, whole and in a window round the player whose view it is: with no
floor and no shade at the model's own 3 cells per metre ("coarse") and at `--cells` ("fine"), and
with the floor at `--floor` and what is hidden cut out of the field ("cut", the layer's default),
in the red of what is bad ("danger") and in a grey ("neutral"), side by side on a sheet per theme.
`--only` keeps some of the five, and `--colour PRESET=#rrggbb` swaps a preset's focus colour for
the run.

`--colours` prints, per preset and mode, the candidates for the focus colour: every OKLCh colour on
a grid that passes `style.check` beside the other meanings, the best of each band of hue by its
worst distance to another meaning for a protan and a deutan reader.

    python docs/research/checks/vision_shade.py --colours
    python docs/research/checks/vision_shade.py --out DIR --cells 10
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from trackviz import layers, player_view, style, vision
from trackviz.scene import Scene
from trackviz.viz import Theme, canvas

matplotlib.use("Agg")
MATCH, FRAME = 1996435, 28184
# half the window round the observer, along and across, in metres; the degrees of OKLCh hue a
# candidate colour stands for; the layer's ways of drawing what the others hide
ZOOM_M = (26.0, 18.0)
HUE_BAND = 30
LOOKS = ("cut", "danger", "neutral")
THEMES = [(name, mode) for name in style.PRESETS for mode in ("dark", "light")]


def candidates(name: str, mode: str) -> list[tuple[float, float, str]]:
    """(hue band, worst colour-blind distance to another meaning, hex) of the best focus colour
    in each band of hue that leaves the palette passing `style.check`."""
    best: dict[int, tuple[float, str]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hue in range(0, 360, 5):
            for level in np.arange(0.45, 0.86, 0.05):
                for chroma in (0.10, 0.14, 0.18, 0.22):
                    c = style.from_oklch(float(level), chroma, hue)
                    r = style.check(style.palette(name, mode, focus=c))
                    if not r.ok:
                        continue
                    worst = min(min(d["protan"], d["deutan"]) for pair, d in r.pairs.items()
                                if "focus" in pair)
                    band = hue // HUE_BAND * HUE_BAND
                    if worst > best.get(band, (0.0, ""))[0]:
                        best[band] = (worst, c)
    return [(band, *best[band]) for band in sorted(best)]


def draw(scene: Scene, t: Theme, options: dict, window: tuple | None, path: Path) -> None:
    """The vision's figure with the layer's `options`, on the whole pitch or a `window` of it."""
    lay = layers.get("vision", **options)
    c = canvas.figure(scene, FRAME, [lay], what={"vision": "Vision"}, theme=t, window=window)
    c.save(path)
    plt.close(c.fig)


def sheet(paths: list[Path], out: Path) -> None:
    """The figures of `paths` side by side, in order, as one image."""
    import PIL.Image
    images = [PIL.Image.open(p).convert("RGB") for p in paths]
    both = PIL.Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)))
    for image, x in zip(images, np.cumsum([0] + [i.width for i in images])):
        both.paste(image, (int(x), 0))
    both.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="a folder for the mock-up's figures")
    ap.add_argument("--only", nargs="+", choices=("coarse", "fine", *LOOKS),
                    help="the variants drawn, all five when left out")
    ap.add_argument("--cells", type=float, default=player_view.CELLS_PER_METRE,
                    help="cells per metre of the fine grid")
    ap.add_argument("--floor", type=float, default=player_view.FLOOR,
                    help="the share of the field's strength at the edge of the view")
    ap.add_argument("--colour", action="append", default=[], metavar="PRESET=#rrggbb")
    ap.add_argument("--colours", action="store_true", help="print the candidate colours")
    args = ap.parse_args()
    if args.colours:
        for name, mode in THEMES:
            now = style.palette(name, mode)["vision"]
            print(f"{name} {mode}, now {now}")
            for band, worst, c in candidates(name, mode):
                L, C, h = style.oklch([c])[0]
                print(f"  hue {band:3d}-{band + HUE_BAND:3d}  {c}  L {L:.2f} C {C:.2f} h {h:5.1f}  "
                      f"worst colour-blind distance {worst:5.1f}")
    if not args.out:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    own = dict(c.split("=") for c in args.colour)
    scene = Scene.load(MATCH)
    ctx = scene.at(FRAME)
    me = ctx.players.set_index("player_id").loc[player_view.observer(ctx, None)]
    zoom = (me.x - ZOOM_M[0], me.x + ZOOM_M[0], me.y - ZOOM_M[1], me.y + ZOOM_M[1])
    tag = "-" + "-".join(dict.fromkeys(v.lstrip("#") for v in own.values())) if own else ""
    bare = {"shade": False, "floor": 0.0}
    variants = {"coarse": bare | {"cells": vision.CELLS_PER_METRE},
                "fine": bare | {"cells": args.cells}} | {
        look: {"cells": args.cells, "shade": look, "floor": args.floor} for look in LOOKS}
    for name, mode in THEMES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = Theme.preset(name, mode, **({"focus": own[name]} if name in own else {}))
        for view, window in (("whole", None), ("zoom", zoom)):
            drawn = []
            for variant in args.only or variants:
                drawn.append(args.out / f"{variant}-{view}-{name}-{mode}{tag}.png")
                draw(scene, t, variants[variant], window, drawn[-1])
            sheet(drawn, args.out / f"sheet-{view}-{name}-{mode}{tag}.png")


if __name__ == "__main__":
    main()
