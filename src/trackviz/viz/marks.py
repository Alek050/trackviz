"""The Marks renderer: any layer's points, labels, lines, arrows and polygons, the geometry that
hangs off a frame or an event (a player's cell, a team's block, a line of defenders, a pass, a
word), drawn in metres so a figure and a video frame of any size show it the same.

A polygon is filled at FILL_ALPHA under the pitch's lines and edged EDGE_M wide over them, so cells
that tile the pitch read as cells and a block as a shape; a line is LINE_M wide, cased where its
colour does not hold 3:1 on the surface, and never in a muted theme (`Theme.case`); an arrow is a
line whose last stretch is the velocity's arrow, as wide and headed as it (`trackviz.viz.paths`);
a point is a dot POINT_M across, or with the star glyph a five-pointed star of the dot's area, so
neither weighs more, or with the disc glyph a disc as wide as a token holding its number, set as
a shirt number in black or white, whichever reads on it; a label is a tag as the viewer's, in the
mark's colour with its letters as high as the shirt numbers, centred on its point and turned by
its angle (`trackviz.viz.furniture.tag`). In the "kit" style a mark takes its team's shirt, both
teams moved to one lightness as a two-team surface's ends are (`trackviz.style.team_ends`), the
shirts as they are where the kits cannot carry that; any other style is a palette role. Dashed
means not real: an estimated or a moved output's lines and edges are cut into the theme's dashes,
an arrow drawn as an outline.

    (out,) = layers.run(layers.get("dominant_regions"), ctx)
    marks.draw(c.ax, out, ctx, kits, c.theme)
    marks.key(c.legend, out, ctx, kits, "Dominant regions · Voronoi", c.theme)
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .. import style
from ..kitcolours import Kit
from ..layers import Context, Marks
from . import paths
from .furniture import STAR_AREA, TAG_INKS, Legend, centred, star, tag
from .pitch import points_per_metre
from .players import NUMBER_SHARE, TOKEN_M
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# set by eye: a fill the pitch's lines read through, an edge and a line as wide as a comet's head
FILL_ALPHA, EDGE_M, LINE_M, POINT_M = 0.30, 0.15, 0.30, 1.0
# over the turf's stripes and a surface, under the pitch's lines; edges, lines, discs and tags over
# them, a disc over the arrows that leave it
FILL_Z, EDGE_Z, LINE_Z, DISC_Z, LABEL_Z = 1.2, 2.0, 4.0, 4.2, 7.5
_REAL = ("measured", "provider model", "derived")


def colours(marks: Marks, kits: Mapping[str, Kit] | None = None,
            theme: Theme | None = None) -> list[str]:
    """Each mark's colour: its team's shirt in the "kit" style, at the lightness both teams share,
    else the role's."""
    t = current(theme)
    if marks.style != "kit":
        return [t.colour(marks.style)] * len(marks.marks)
    if kits is None or any(m.team not in ("home", "away") for m in marks.marks):
        raise ValueError("marks in the 'kit' style need each mark's team and the match's kits "
                         "(trackviz.kitcolours.match_kits)")
    ends = style.team_ends(kits["away"].shirt, kits["home"].shirt, t.palette)
    shirt = dict(zip(("away", "home"), ends or (kits["away"].shirt, kits["home"].shirt)))
    return [t.palette.tone(shirt[m.team]) for m in marks.marks]


def draw(ax: Axes, marks: Marks, ctx: Context, kits: Mapping[str, Kit] | None = None,
         theme: Theme | None = None, surface: str = "stage") -> list:
    """Every mark of `marks` on `ax`, in metres, on the pitch of the context's match. `kits` is
    `trackviz.kitcolours.match_kits`'s, which the "kit" style draws in; `surface` is what the
    marks sit on, the stage or the turf. Returns the artists, so a video frame can replace them."""
    from matplotlib.patches import Polygon
    t = current(theme)
    bg = t.palette.surfaces[surface]
    per_m = points_per_metre(ax)
    dashed = (marks.provenance or "measured") not in _REAL
    line_style = t.linestyle("estimated" if dashed else "measured")
    arts = []
    for m, colour in zip(marks.marks, colours(marks, kits, t)):
        xy = np.asarray(m.xy, float)[:, :2]
        if m.kind == "polygon":
            arts.append(ax.add_patch(Polygon(xy, closed=True, facecolor=colour, alpha=FILL_ALPHA,
                                             edgecolor="none", zorder=FILL_Z)))
            arts.append(ax.add_patch(Polygon(xy, closed=True, fill=False, edgecolor=colour,
                                             lw=EDGE_M * per_m, linestyle=line_style,
                                             joinstyle="round", zorder=EDGE_Z)))
        elif m.kind in ("line", "arrow"):
            # an arrow's last stretch is the velocity's arrow, its line the stretches before it
            line = xy[:-1] if m.kind == "arrow" else xy
            case = t.case(colour, bg)
            if case and len(line) > 1:
                arts += ax.plot(*line.T, color=case, lw=2 * LINE_M * per_m, zorder=LINE_Z - 0.1,
                                solid_capstyle="round", linestyle=t.linestyle(
                                    "estimated" if dashed else "measured", 2.0, under=1.0))
            if len(line) > 1:
                arts += ax.plot(*line.T, color=colour, lw=LINE_M * per_m, linestyle=line_style,
                                solid_capstyle="round", dash_capstyle="round", zorder=LINE_Z)
            if m.kind == "arrow":
                arts += _head(ax, xy[-2], xy[-1], colour, case, not dashed)
        elif m.kind == "point" and m.glyph == "disc":
            arts += disc(ax, xy[0], m.number, colour, t, bg)
        elif m.kind == "point" and m.glyph == "star":
            arts.append(ax.add_patch(Polygon(star(xy[0], POINT_M / 2 * STAR_AREA), closed=True,
                                             facecolor=colour, edgecolor=t.case(colour, bg) or bg,
                                             lw=0.8, zorder=LINE_Z + 0.1)))
        elif m.kind == "point":
            arts.append(ax.scatter(*xy[:1].T, s=(POINT_M * per_m) ** 2, color=colour,
                                   edgecolors=t.case(colour, bg) or bg, linewidths=0.8,
                                   zorder=LINE_Z + 0.1))
        else:
            arts += tag(ax, *xy[0], m.text, colour, t, NUMBER_SHARE * TOKEN_M, LABEL_Z,
                        middle=True, angle=m.angle)
    return arts


def _head(ax: Axes, start: np.ndarray, end: np.ndarray, colour: str, case: str | None,
          real: bool) -> list:
    """An arrow's last stretch, from `start` to `end` in metres, as the velocity's arrow is drawn
    (`paths.arrow`, `paths.ARROW_M`), its shaft as wide as a line; nothing for no length."""
    d = np.asarray(end, float) - np.asarray(start, float)
    length = float(np.hypot(*d))
    if not length:
        return []
    return [paths.arrow(ax, np.asarray(start, float), d / length, length, paths.ARROW_M, colour,
                        case, real, LINE_Z)]


def disc(ax: Axes, at: np.ndarray, number: str, colour: str, theme: Theme | None = None,
         under: str | None = None) -> list:
    """A disc TOKEN_M across at `at`, in metres, in `colour`, edged as a token is, in the ink that
    reads where the colour does not hold 3:1 on `under` and else in a hairline of it, holding
    `number` centred by its ink, NUMBER_SHARE of the disc high, in black or white, whichever
    reads on it (`furniture.TAG_INKS`). Returns its artists, the disc first."""
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.transforms import Affine2D
    t = current(theme)
    under = under or t.palette.stage
    face = t.font("label")
    ink = max(TAG_INKS, key=lambda i: style.contrast(colour, i))
    x, y = (float(v) for v in at[:2])
    return [ax.add_patch(Circle((x, y), TOKEN_M / 2, facecolor=colour, lw=1.0, zorder=DISC_Z,
                                edgecolor=t.case(colour, under) or under)),
            ax.add_patch(PathPatch(centred(number, (tuple(face["family"]), face["weight"])),
                                   facecolor=ink, edgecolor="none", zorder=DISC_Z + 0.01,
                                   transform=Affine2D().scale(NUMBER_SHARE * TOKEN_M)
                                   .translate(x, y) + ax.transData))]


def key(legend: Legend, marks: Marks, ctx: Context, kits: Mapping[str, Kit] | None, what: str,
        theme: Theme | None = None, surface: str = "stage", heading: bool = True) -> None:
    """The marks' keys under a heading `what`, or with no heading, a map's row: in the "kit" style
    one per team, named by the words its marks carry, a formation say, else by the match sheet, a
    patch as its polygons show over the surface, an arrow, a disc or, with none of those, a line;
    else one key in the role's colour, the polygons' patch, an arrow, a line, a disc, a star or a
    dot, in the words the first mark that is not a label carries, or `what` again where none
    carries any. A disc's key holds the first disc's number."""
    t = current(theme)
    if heading:
        legend.heading(what)
    bg = t.palette.surfaces[surface]
    seen = dict(zip((m.team for m in marks.marks), colours(marks, kits, t)))
    kinds = {m.kind for m in marks.marks}
    number = next((m.number for m in marks.marks if m.glyph == "disc"), "")
    dashed = (marks.provenance or "measured") not in _REAL
    if marks.style == "kit":
        for team in ("home", "away"):
            if team not in seen:
                continue
            name = next((m.text for m in marks.marks if m.team == team and m.text
                         and m.kind != "label"),
                        ctx.match.sheet.get(f"{team}_team", {}).get("short_name", team))
            if "polygon" in kinds:
                legend.swatch(style.over(seen[team], FILL_ALPHA, bg), name, kind="patch",
                              edge=seen[team], dashed=dashed, layer=t)
            elif "arrow" in kinds:
                legend.arrow(seen[team], name, layer=t, real=not dashed)
            elif number:
                legend.disc(seen[team], number, name)
            else:
                legend.swatch(seen[team], name, dashed=dashed, layer=t)
        return
    colour = t.colour(marks.style)
    words = next((m.text for m in marks.marks if m.kind != "label" and m.text), what)
    if "polygon" in kinds:
        legend.swatch(style.over(colour, FILL_ALPHA, bg), words, kind="patch", edge=colour,
                      dashed=dashed, layer=t)
    elif "arrow" in kinds:
        legend.arrow(colour, words, layer=t, real=not dashed)
    elif "line" in kinds:
        legend.swatch(colour, words, dashed=dashed, layer=t)
    elif number:
        legend.disc(colour, number, words)
    elif any(m.glyph == "star" for m in marks.marks):
        legend.swatch(colour, words, kind="star", layer=t)
    else:
        legend.swatch(colour, words, kind="dot", layer=t)
