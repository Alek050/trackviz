"""Each preset, dark and light, as readers with and without a colour-vision deficiency see it.

`style.check` measures every two meanings; this prints its report for each preset, then the pairs
the hierarchy makes when layers combine, each meaning at full strength against every one in the
muted palette (`style.muted`), itself included, since two layers of one meaning share its colour,
those under the check's target for a colour-blind reader. Given a path, it draws the layers (the
vision field, two passing lanes inside their edges, the offside line with two positions, pressure on
the carrier and a run) on the dark mode's turf and on the light mode's stage, cased where
`style.casing` cases them, then passes the whole picture through Machado et al. (2009) at severity
1 for protan and deutan readers, pixel by pixel.

    python docs/research/checks/palette_cvd.py palettes.png
"""
import itertools
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from trackviz import style

matplotlib.use("Agg")
VIEWS = ("normal", "protan", "deutan")


def scene(ax: plt.Axes, p: style.Palette) -> None:
    """The layers on at once in a 12 by 6 box, on the turf's bands in the dark mode."""
    dark = p.mode == "dark"
    surface = p.turf if dark else p.stage
    ax.set_facecolor(p.stage)
    for i in range(6 if dark else 0):
        ax.add_patch(plt.Rectangle((2 * i, 0), 2, 6, zorder=0,
                                   color=p.turf_dark if i % 2 else p.turf))
    yy, xx = np.mgrid[0:6:200j, 0:12:400j]
    field = np.zeros((200, 400, 4))
    field[..., :3] = style.srgb([p["vision"]])[0]
    field[..., 3] = 0.75 * np.exp(-(((xx - 3) / 2.2) ** 2 + ((yy - 3) / 1.6) ** 2))
    ax.imshow(field, extent=(0, 12, 0, 6), origin="lower", zorder=1)
    t = np.linspace(0, 1, 40)
    marks = [((6.0, 10.5), (1.2, 4.6), "accent", 11), ((6.0, 8.8), (1.2, 2.4), "pressure", 7),
             ((9.6, 9.6), (0.2, 5.8), "offside_line", 3), ((4.6, 5.4), (0.6, 0.6), "pressure", 5),
             (1 + 4 * t, 5.2 - 0.6 * t ** 2, "runs", 4)]
    for xs, ys, role, width in marks:
        case = style.casing(p[role], surface)
        if case:
            ax.plot(xs, ys, lw=width + 2, color=case, solid_capstyle="round", zorder=2)
        ax.plot(xs, ys, lw=width, color=p[role], solid_capstyle="round", zorder=3)
    for xs, ys, _, width in marks[:2]:                 # each lane inside its edge
        ax.plot(xs, ys, lw=width - 2, color=p["options"], solid_capstyle="round", zorder=4)
    ax.scatter([10.2, 10.9], [3.8, 1.6], s=150, color=p["offside_position"], lw=1.5, zorder=5,
               edgecolor=style.casing(p["offside_position"], surface) or p.stage)
    ax.set_xlim(-0.3, 12.3)
    ax.set_ylim(-0.3, 6.3)
    ax.axis("off")


def seen(img: np.ndarray, view: str) -> np.ndarray:
    """An (h, w, 3) sRGB picture in [0, 1] as a reader with `view` sees it."""
    if view == "normal":
        return img
    lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    return style.encode(lin.reshape(-1, 3) @ style.MACHADO_2009[view].T).reshape(img.shape)


def hierarchy(p: style.Palette) -> list[tuple[float, str, str]]:
    """Each meaning at full strength against every one muted, itself included, by the closer of
    the protan and the deutan reader's ΔE, those under the check's target."""
    m = style.muted(p)
    pairs = ((min(style.delta_e([p[a]], [m[b]], k)[0, 0] for k in ("protan", "deutan")), a, b)
             for a, b in itertools.product(style.MEANINGS, repeat=2))
    return sorted(d for d in pairs if d[0] < style.CVD_TARGET)


palettes = [style.palette(name, mode) for name in style.PRESETS for mode in ("dark", "light")]
for p in palettes:
    report = style.check(p)
    print(f"{p.name} {p.mode}: {'passes' if report.ok else 'fails'}\n{report}")
    low = hierarchy(p)
    faint = [m for m, c in style.muted(p).meanings.items() if style.contrast(c, p.stage) < 3]
    print(f"hierarchy, full over muted under {style.CVD_TARGET:g} for a colour-blind reader: "
          + ("; ".join(f"{a} over muted {b} {d:.1f}" for d, a, b in low) or "none")
          + f"\nmuted under 3:1 on the stage: {len(faint)} of {len(p.meanings)}"
          + (f" ({', '.join(faint)})" if faint else "") + "\n")
if len(sys.argv) > 1:
    fig, axes = plt.subplots(len(palettes), len(VIEWS), figsize=(15, 3.2 * len(palettes)),
                             facecolor=style.GREYS[950])
    for row, p in zip(axes, palettes):
        f, ax = plt.subplots(figsize=(6, 3), dpi=100, facecolor=p.stage)
        scene(ax, p)
        f.canvas.draw()
        img = np.asarray(f.canvas.buffer_rgba())[..., :3] / 255
        plt.close(f)
        for a, view in zip(row, VIEWS):
            a.imshow(seen(img, view))
            a.set_title(f"{p.name} {p.mode} · {view}", color=style.GREYS[50], fontsize=10,
                        loc="left")
            a.axis("off")
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=110, facecolor=style.GREYS[950])
    print(f"figure: {sys.argv[1]}")
