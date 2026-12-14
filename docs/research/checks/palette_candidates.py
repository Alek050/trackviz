"""The candidate palettes of a few colours for every layer, measured on white, black and the turf
before one is set.

Each candidate keeps the colour by meaning, green what a team can reach and red what is dangerous
or bad, and gives one more colour, or none, to what a model points at without taking a side: the
passing options, the line breaks, the offside line and the vision. Everything else takes no side and
is drawn in the mode's ink. For each candidate it prints, unrounded:

- each colour's OKLCh, its WCAG contrast on the light stage and panel, the dark stage and panel and
  the turf's two greens, and the ink it is cased in where it falls under 3:1 (`style.casing`);
- the ink a tag's words take on it and their contrast;
- every two colours, the mode's ink among them, as OKLab ΔE × 100 for normal vision and for protan,
  deutan and tritan readers (Machado et al. 2009 at severity 1), against `style.check`'s floors;
- each colour against the turf the same way, which is what a field on the turf has to show;
- each colour at full strength against itself muted (`style.muted`), which is how two layers that
  share it are told apart;
- the nearest of SkillCorner's and PySport's colours, as the Cup's own page names them.

With --figure DIR it draws each candidate's colours as fields, lanes inside their edges, the
offside line with two positions, a ring and a run, on the light stage, the dark stage and the
turf, as readers with and without a colour-vision deficiency see them, one file a candidate and one
of them all; with --frames as well, the standard figure of the passing options and the offside
line at one frame, in each candidate on each background.

    python docs/research/checks/palette_candidates.py --figure DIR --frames
"""
import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from trackviz import style

matplotlib.use("Agg")

# The Cup's page names its two brands' colours in its stylesheet
# (https://pysport.org/static/css/main.54e323e0.css): SkillCorner's call to action #3cfe6c,
# PySport's #2fd3fe, and its links #3498db; PySport's logo is #073a4f (/favicon.svg). The page
# names no red, so SkillCorner's is skillcornerviz's, as the skillcorner preset takes it.
BRANDS = {"SkillCorner green": "#3cfe6c", "PySport cyan": "#2fd3fe", "PySport blue": "#3498db",
          "PySport navy": "#073a4f", "SkillCorner red": style.PRESETS["skillcorner"]["danger"]}
# The red of every candidate, picked by eye beside five others on the three backgrounds: it holds
# 3:1 on white and 4.5:1 under black words. It is not the furthest such red from the turf for a
# colour-blind reader: #f66377 holds both and stands 8.7 from it, past the check's target
RED = "#f05465"
# The vivid blue is OKLCh (0.62, 0.20, 260), set by eye: deeper and more vivid than PySport's
# blue, so it holds 3:1 on the light panel and stands further from the turf and the kits
CANDIDATES = {
    "Vivid blue": {"safe": BRANDS["SkillCorner green"], "danger": RED, "focus": "#3480fc"},
    "PySport blue": {"safe": BRANDS["SkillCorner green"], "danger": RED,
                     "focus": BRANDS["PySport blue"]},
    "Two colours": {"safe": BRANDS["SkillCorner green"], "danger": RED, "focus": None},
    "PySport cyan": {"safe": BRANDS["SkillCorner green"], "danger": RED,
                     "focus": BRANDS["PySport cyan"]},
}
ROLES = {"safe": ("accent", "space"),
         "danger": ("pressure", "dangerous_space", "obso", "offside_position"),
         "focus": ("options", "line_breaks", "offside_line", "vision")}
VIEWS = ("normal", "protan", "deutan")


def surfaces(mode: str) -> dict[str, str]:
    p = style.palette("trackviz", mode)
    return {"stage": p.stage, "panel": p.panel, "turf": p.turf, "turf_dark": p.turf_dark}


def colours(c: dict, mode: str) -> dict[str, str]:
    """A candidate's colour by meaning in a mode, the neutral and a missing focus the mode's ink."""
    ink = style.INKS[0] if mode == "dark" else style.INKS[1]
    return {k: v for k, v in c.items() if v} | {"neutral": ink}


def palette(c: dict, mode: str) -> style.Palette:
    """The trackviz preset in `mode` with each role in its candidate colour, whatever meanings
    `style` names, so the package draws the candidate as it would draw it set."""
    own = colours(c, mode)
    by_role = {r: own.get(m, own["neutral"]) for m, roles in ROLES.items() for r in roles}
    base = style.palette("trackviz", mode)
    return replace(base, name="candidate", meanings={
        m: by_role.get(roles[0], own["neutral"]) for m, roles in style.MEANINGS.items()})


def report(name: str, c: dict) -> list[str]:
    out = [f"{name}: " + ", ".join(f"{k} {v or 'the ink'}" for k, v in c.items())]
    for mode in ("dark", "light"):
        own, s = colours(c, mode), surfaces(mode)
        out.append(f"  {mode}: colour, OKLCh L C h, contrast on stage panel turf turf_dark, "
                   "cased in, tag words")
        for m, col in own.items():
            L, C, h = style.oklch([col])[0]
            cells = []
            for bg in s.values():
                case = style.casing(col, bg)
                cells.append(f"{style.contrast(col, bg):.3f}" + (f" ({case})" if case else ""))
            word = max(style.INKS, key=lambda i: style.contrast(col, i))
            out.append(f"    {m:8s} {col} {L:.4f} {C:.4f} {h:6.2f}  " + "  ".join(cells)
                       + f"  {word} {style.contrast(col, word):.3f}")
        out.append("    pairs, ΔE normal protan deutan tritan")
        for (a, x), (b, y) in itertools.combinations(own.items(), 2):
            d = [style.delta_e([x], [y], k)[0, 0] for k in (None, "protan", "deutan", "tritan")]
            flag = ("FAIL" if d[0] < style.NORMAL_FLOOR or min(d[1:3]) < style.CVD_FLOOR else
                    "under target" if min(d[1:3]) < style.CVD_TARGET else "")
            out.append(f"    {a:8s} {b:8s} " + " ".join(f"{v:6.2f}" for v in d) + f"  {flag}")
        out.append("    against the turf and the darker turf, ΔE normal protan deutan tritan")
        for m, col in own.items():
            d = [[style.delta_e([col], [s[t]], k)[0, 0] for k in (None, "protan", "deutan",
                                                                   "tritan")]
                 for t in ("turf", "turf_dark")]
            out.append(f"    {m:8s} " + "  ".join(" ".join(f"{v:6.2f}" for v in row)
                                                  for row in d))
        stage = s["stage"]
        out.append("    full against itself muted, the closer of protan and deutan: " + ", ".join(
            f"{m} {min(style.delta_e([col], [style.mix(col, stage, style.MUTE)], k)[0, 0] for k in ('protan', 'deutan')):.2f}"  # noqa: E501
            for m, col in own.items()))
    for m, col in c.items():
        if col:
            near = min(BRANDS, key=lambda b: style.delta_e([col], [BRANDS[b]])[0, 0])
            out.append(f"  {m} nearest brand colour: {near} {BRANDS[near]}, ΔE "
                       f"{style.delta_e([col], [BRANDS[near]])[0, 0]:.2f}")
    return out


# ── the figures ───────────────────────────────────────────────────────────────────────────────

GROUNDS = (("light stage", "light"), ("dark stage", "dark"), ("turf", "dark"))


def scene(ax: plt.Axes, c: dict, ground: str, mode: str) -> None:
    """Fields of each colour along the top, and below them two lanes inside a green and a red edge,
    the offside line with two positions, a red ring and a run in the ink, cased where
    `style.casing` cases them."""
    own, s = colours(c, mode), surfaces(mode)
    under = s["turf"] if ground == "turf" else s["stage"]
    ax.figure.set_facecolor(under)
    if ground == "turf":
        for i in range(6):
            ax.add_patch(plt.Rectangle((2 * i, 0), 2, 6, color=s["turf_dark" if i % 2 else "turf"],
                                       zorder=0))
    yy, xx = np.mgrid[0:6:200j, 0:12:400j]
    focus = own.get("focus", own["neutral"])
    for x0, col in ((2, own["safe"]), (6, own["danger"]), (10, focus)):
        field = np.zeros((200, 400, 4))
        field[..., :3] = style.srgb([col])[0]
        field[..., 3] = 0.8 * np.exp(-(((xx - x0) / 1.5) ** 2 + ((yy - 4.4) / 1.0) ** 2))
        ax.imshow(field, extent=(0, 12, 0, 6), origin="lower", zorder=1)

    def line(xs, ys, col, width, z=2):
        case = style.casing(col, under)
        if case:
            ax.plot(xs, ys, lw=width + 2, color=case, solid_capstyle="round", zorder=z)
        ax.plot(xs, ys, lw=width, color=col, solid_capstyle="round", zorder=z + 0.5)

    t = np.linspace(0, 1, 40)
    for (xs, ys), edge in ((((0.6, 4.6), (0.6, 2.4)), own["safe"]),
                           (((0.6, 4.2), (0.6, 0.4)), own["danger"])):
        line(xs, ys, edge, 11)
        ax.plot(xs, ys, lw=7, color=focus, solid_capstyle="round", zorder=3)
    line((8.2, 8.2), (0.2, 3.0), focus, 3)
    line(5.2 + 2 * t, 0.4 + 2.2 * t ** 2, own["neutral"], 3)
    for x, y in ((8.9, 0.8), (9.1, 2.2)):
        ax.scatter(x, y, s=140, color=own["danger"], lw=1.5, zorder=5,
                   edgecolor=style.casing(own["danger"], under) or under)
    ax.add_patch(plt.Circle((11, 1.5), 0.45, fill=False, lw=4, color=own["danger"], zorder=4))
    ax.scatter(11, 1.5, s=110, color="#7f7f7f", zorder=5)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")


def seen(img: np.ndarray, view: str) -> np.ndarray:
    """An (h, w, 3) sRGB picture in [0, 1] as a reader with `view` sees it."""
    if view == "normal":
        return img
    lin = style.decode(img.reshape(-1, 3))
    return style.encode(lin @ style.MACHADO_2009[view].T).reshape(img.shape)


def picture(c: dict, ground: str, mode: str) -> np.ndarray:
    f, ax = plt.subplots(figsize=(6, 3), dpi=100)
    f.subplots_adjust(0, 0, 1, 1)
    scene(ax, c, ground, mode)
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., :3] / 255
    plt.close(f)
    return img


def figures(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    grey = style.GREYS[500]
    every, axes = plt.subplots(len(CANDIDATES), 3, figsize=(15, 2.7 * len(CANDIDATES)),
                               facecolor=grey)
    for k, (row, (name, c)) in enumerate(zip(axes, CANDIDATES.items()), 1):
        one, grid = plt.subplots(3, 3, figsize=(15, 8.1), facecolor=grey)
        for j, (ground, mode) in enumerate(GROUNDS):
            img = picture(c, ground, mode)
            row[j].imshow(img)
            row[j].set_title(f"{k}. {name} · {ground}", loc="left", fontsize=10)
            row[j].axis("off")
            for i, view in enumerate(VIEWS):
                grid[i, j].imshow(seen(img, view))
                grid[i, j].set_title(f"{ground} · {view}", loc="left", fontsize=10)
                grid[i, j].axis("off")
        one.suptitle(f"{k}. {name}", x=0.01, ha="left")
        one.tight_layout()
        one.savefig(folder / f"candidate_{k}.png", dpi=80, facecolor=grey)
        plt.close(one)
    every.tight_layout()
    every.savefig(folder / "candidates.png", dpi=80, facecolor=grey)
    plt.close(every)
    print(f"figures: {folder}")


def frames(folder: Path, match: str = "1996435", frame: int = 28163) -> None:
    """The standard figure of the passing options over the offside line at one frame, on a box
    round the play, in each candidate on the light stage, the dark stage and the turf, a file
    a candidate."""
    from trackviz import layers
    from trackviz.scene import Scene
    from trackviz.viz import canvas
    from trackviz.viz.theme import Theme
    from trackviz.viz.video import pixels
    scene_ = Scene.load(match)
    lays = [layers.get("passing_options"), layers.get("offside")]
    for k, c in enumerate(CANDIDATES.values(), 1):
        drawn = []
        for ground, mode in GROUNDS:
            theme = Theme(palette=palette(c, mode), dpi=110)
            fig_ = canvas.figure(scene_, frame, lays, theme=theme, turf=ground == "turf",
                                 window=(-55.0, 5.0, -22.0, 22.0))
            drawn.append(pixels(fig_)[..., :3])
            plt.close(fig_.fig)
        plt.imsave(folder / f"frames_{k}.png", np.concatenate(drawn, 1))
    print(f"frames: {folder}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--figure", type=Path)
    a.add_argument("--frames", action="store_true", help="the real frame too, into --figure")
    args = a.parse_args()
    for name, c in CANDIDATES.items():
        print("\n".join(report(name, c)) + "\n")
    if args.figure:
        figures(args.figure)
        if args.frames:
            frames(args.figure)
