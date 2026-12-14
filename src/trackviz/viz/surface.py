"""The Surface renderer: any layer's field over the pitch, in the colour of what it means, its value
setting the opacity, so the pitch shows through where the field says little.

A one-team field is the role's colour, its opacity rising from ALPHA[0] at 0 to ALPHA[1] at 1, or
at the field's `vmax` when it is not a share. A two-team field (`diverging`) is one team's shirt
below 0.5 and the other's above, both at one lightness (`trackviz.style.team_ends`), its opacity
rising from ALPHA[0] where neither team leads to ALPHA[1] where one holds it all, so where no one
leads the field fades into the pitch; where the kits cannot carry it, Crameri's map stands in for
the shirts. A two-sided field that is not two teams draws each side in its role's colour as the
palette has it, since green and red moved to one lightness fall together for a colour-blind
reader; the side that stands out more over what the field sits on is held back toward the
other's strength, so a value as far from the middle reads about as strong on either side, but
only as far as its two ends stay CVD_TARGET apart for a protan and a deutan reader
(`trackviz.style.check`'s target). The opacity is spread so that every step of the value looks
the same over the colour the field sits on, the stage or the turf (`trackviz.style.even`): rising
straight with the value, it would leave the lowest values all but invisible. In a muted theme
every colour, the shirts and Crameri's included, sits halfway to the stage (`Theme.muted`). The
cells are smoothed for display by spline36 on the values before they are coloured, so every colour
drawn is a colour of the map; the field is clipped to the pitch and sits over the turf's stripes
and under the pitch's lines. `key` draws the same map in the legend, over the colour the field sits
on, so the bar reads as the pitch does. A cell with no value draws nothing, and a field with a
floor (`Surface.floor`) starts that share of the way up its map, the bar with it, so its lowest
values read apart from the pitch round it. What something in the way takes of a field
(`Surface.shade`) is drawn under it in a role's colour, the red of what is bad, or a grey, the
neutral halfway to the stage, each with its key; or cut out of the field, the pitch showing
through it (`Surface.shade_style`).

A field with a size per cell (`Surface.size`) is drawn as tiles: each cell a square of that share
of the cell's area, TILE_FILL of its side at full size so neighbours keep a gap, centred on it,
opaque, in its value's colour laid over the tiles' base, what takes no side most of the way to
the stage (`base`), so a cell that says nothing still shows its size and a faint value its hue.
Its key is the bar and a square for each of the layer's size samples (`Surface.key`), as large as
on the pitch.

    (out,) = layers.run(layers.get("pitch_control"), ctx)
    surface.draw(c.ax, out, ctx, kits, c.theme, surface="turf")
    surface.key(c.legend, out, ctx, kits, "Control of the space", c.theme, surface="turf")
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .. import style
from ..kitcolours import Kit
from ..layers import Context, Surface
from .furniture import Legend
from .pitch import points_per_metre
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Colormap

# the opacity where the value says nothing and where it says everything, set by eye on the stage
# and on the turf: a floor above nothing veils the whole pitch and leaves a step at its lines
ALPHA = (0.0, 0.90)
SMOOTH = "spline36"
ZORDER = 1.0            # over the turf's stripes (0.5), under the pitch's lines (1.5)
TILE_FILL = 0.85        # set by eye: a full tile's side against its cell's, leaving a gap
# how far toward the stage the tiles' base sits, set by eye: at half way a faint red over it
# read brown, and nearer the stage than this a tile that says nothing was lost
TILE_BASE = 0.8
TOP_STEPS = 900         # a two-sided field's stronger side is lowered in steps of 0.001 opacity


def table(field: Surface, kits: Mapping[str, Kit] | None = None, theme: Theme | None = None,
          surface: str = "stage", n: int = 256) -> np.ndarray:
    """(n, 4) RGBA in [0, 1] that the field's values from 0 to 1 are drawn in on `surface`, each
    step the same CIEDE2000 difference over it (`trackviz.style.even`)."""
    t = current(theme)
    if surface not in t.palette.surfaces:
        raise KeyError(f"no surface {surface!r} in a {t.palette.mode} palette")
    return _rgba(field, kits, t, t.palette.surfaces[surface], n)


def _rgba(field: Surface, kits: Mapping[str, Kit] | None, t: Theme, under: str,
          n: int) -> np.ndarray:
    """`table` over any colour `under`."""
    p = t.palette
    u = np.linspace(0, 1, style.EVEN_SAMPLES)
    if not field.diverging:
        return _ramp(t.colour(field.style), under, n)
    roles = field.style.split("|")
    ends = style.team_ends(*_shirts(field, kits), p) if field.style == "kit" else None
    top = np.full(len(u), ALPHA[1])
    if len(roles) == 2:
        left, right = style.srgb([t.colour(roles[0]), t.colour(roles[1])])
        rgb = np.where(u[:, None] < 0.5, left, right)
        tops = _tops(left, right, under)
        top = np.where(u < 0.5, tops[0], tops[1])
    elif ends:
        left, right = style.srgb([p.tone(ends[0]), p.tone(ends[1])])
        rgb = np.where(u[:, None] < 0.5, left, right)
    else:
        base = style.crameri(style.DIVERGING_FALLBACK[p.mode])
        # `Palette.tone`'s move toward the stage, kept off 8-bit steps
        if p.fade:
            ok, stage = style.oklab_linear(style.decode(base)), style.oklab([p.stage])
            base = style.encode(style.oklab_to_linear(ok + p.fade * (stage - ok)))
        x = np.linspace(0, 1, len(base))
        rgb = np.stack([np.interp(u, x, base[:, k]) for k in range(3)], 1)
    rgba = np.c_[rgb, ALPHA[0] + (top - ALPHA[0]) * np.abs(2 * u - 1)]
    return style.even(rgba, under, n, centre=True)


def _ramp(colour: str, under: str, n: int) -> np.ndarray:
    """(n, 4) RGBA of one colour, its opacity from ALPHA[0] to ALPHA[1] in steps that look even
    over `under`."""
    u = np.linspace(0, 1, style.EVEN_SAMPLES)
    rgb = np.tile(style.srgb([colour]), (len(u), 1))
    return style.even(np.c_[rgb, ALPHA[0] + (ALPHA[1] - ALPHA[0]) * u], under, n)


def _tops(left: np.ndarray, right: np.ndarray, under: str) -> tuple[float, float]:
    """The opacity each side of a two-sided field ends at, its sRGB `left` and `right` over
    `under`: ALPHA[1] for the side that stands out less there (CIEDE2000), and the other lowered
    from ALPHA[1], TOP_STEPS steps down, while it still stands out as much and the two ends stay
    CVD_TARGET apart for a protan and a deutan reader (`trackviz.style.check`'s target). Read on
    a scan, since that distance need not shrink steadily as the side fades."""
    bg = style.srgb([under])[0]
    ground = style.lab_rgb(bg[None])
    alphas = np.linspace(ALPHA[1], 0.0, TOP_STEPS + 1)[:, None]
    reach = [style.ciede2000(style.lab_rgb(alphas * rgb + (1 - alphas) * bg), ground)
             for rgb in (left, right)]
    strong = int(reach[1][0] > reach[0][0])
    weak = ALPHA[1] * (left, right)[1 - strong] + (1 - ALPHA[1]) * bg
    ends = alphas * (left, right)[strong] + (1 - alphas) * bg
    apart = np.min([style.delta_e_rgb(ends, weak[None], k)[:, 0] for k in ("protan", "deutan")],
                   axis=0)
    held = (reach[strong] >= reach[1 - strong][0]) & (apart >= style.CVD_TARGET)
    last = len(held) if held.all() else int(np.argmin(held))
    tops = [ALPHA[1], ALPHA[1]]
    tops[strong] = float(alphas[max(last - 1, 0), 0])
    return tops[0], tops[1]


def base(theme: Theme | None = None) -> str:
    """The colour a tile is laid over: what takes no side, TILE_BASE of the way to the stage,
    near enough to it that a faint tint over it keeps its hue."""
    p = current(theme).palette
    return style.mix(p["neutral"], p.stage, TILE_BASE)


def tile_colours(field: Surface, kits: Mapping[str, Kit] | None = None,
                 theme: Theme | None = None, n: int = 256) -> np.ndarray:
    """(n, 3) opaque sRGB in [0, 1] that a tiled field's values from 0 to 1 are drawn in: its
    map, each step the same CIEDE2000 difference over the tiles' base (`base`), laid over it."""
    t = current(theme)
    under = base(t)
    rgba = _rgba(field, kits, t, under, n)
    return rgba[:, 3:] * rgba[:, :3] + (1 - rgba[:, 3:]) * style.srgb([under])[0]


def colormap(field: Surface, kits: Mapping[str, Kit] | None = None, theme: Theme | None = None,
             surface: str = "stage") -> Colormap:
    """`table` as a matplotlib colormap, transparent where a value is missing."""
    from matplotlib.colors import ListedColormap
    return ListedColormap(table(field, kits, theme, surface), name="surface").with_extremes(
        bad=(0, 0, 0, 0))


def shade_colormap(role: str = "neutral", theme: Theme | None = None,
                   surface: str = "stage") -> Colormap:
    """The map a field's shade is drawn in (`Surface.shade_style`): a role's colour, the
    neutral's as a secondary layer draws it, a grey halfway to the stage (`Theme.muted`), or a
    colour of one's own, "#rrggbb", its opacity rising with the share hidden in steps that look
    even over `surface`."""
    from matplotlib.colors import ListedColormap
    t = current(theme)
    if role == "neutral":
        t = t.muted()
    return ListedColormap(_ramp(role if role.startswith("#") else t.colour(role),
                                t.palette.surfaces[surface], 256), name="shade")


def draw(ax: Axes, field: Surface, ctx: Context, kits: Mapping[str, Kit] | None = None,
         theme: Theme | None = None, surface: str = "stage", smooth: str = SMOOTH,
         vmin: float = 0.0, vmax: float | None = None) -> list:
    """`field` on `ax`, in metres, clipped to the pitch of the context's match and to what the
    axes show of it, as a field or, with a size per cell, as tiles. `kits` is
    `trackviz.kitcolours.match_kits`'s, which a two-team field in the "kit" style draws its ends
    in; `surface` is what it sits on, the stage or the turf; `smooth` is matplotlib's
    interpolation of the values, "nearest" for the bare cells; `vmax` the value drawn at full
    strength, the field's own (`Surface.vmax`) or 1 when None. A field's shade is drawn just
    under it. Returns the artists, the field first, so a video frame can replace them."""
    from matplotlib.patches import Rectangle
    t = current(theme)
    x, y, values, size, shade = _ascending(field)
    dx, dy = _step(x, "x"), _step(y, "y")
    top = vmax if vmax is not None else field.vmax or 1.0

    def image(grid: np.ndarray, cmap: Colormap, span: tuple[float, float], z: float) -> object:
        return ax.imshow(np.asarray(grid, float), cmap=cmap, vmin=span[0], vmax=span[1],
                         origin="lower", interpolation=smooth, interpolation_stage="data",
                         extent=(x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2),
                         aspect="auto", zorder=z)

    if size is not None:
        arts = [_tiles(ax, field, (x, y, values, size), (dx, dy), (vmin, top), kits, t)]
    else:
        # a floor f draws the lowest value at f of the map: the map's 0 moved down to match
        low = vmin - field.floor / (1 - field.floor) * (top - vmin)
        cut = shade is not None and field.shade_style == "cut"
        grid, span = values, (low, top)
        if cut:
            # a cut lowers the field's own level by the share hidden, down to the pitch: an
            # opacity per pixel left dots where the interpolation overshot a shade of 1
            grid, span = (np.asarray(values, float) - low) / (top - low) * (1 - shade), (0.0, 1.0)
        arts = [image(grid, colormap(field, kits, t, surface), span, ZORDER)]
        if shade is not None and not cut:
            arts.append(image(shade, shade_colormap(field.shade_style, t, surface), (0.0, 1.0),
                              ZORDER - 0.1))
    # a clip path of its own replaces the axes' box, so a window's limits are part of it
    half = np.array([ctx.match.pitch_length, ctx.match.pitch_width]) / 2
    shown = np.sort([ax.get_xlim(), ax.get_ylim()], axis=1)
    low, high = np.maximum(-half, shown[:, 0]), np.minimum(half, shown[:, 1])
    for art in arts:
        art.set_clip_path(Rectangle(low, *(high - low), transform=ax.transData))
    return arts


def _tiles(ax: Axes, field: Surface, grid: tuple[np.ndarray, ...], step: tuple[float, float],
           span: tuple[float, float], kits: Mapping[str, Kit] | None,
           t: Theme) -> PolyCollection:
    """Each cell of `grid`, (x, y, values, size) in ascending order, that has a size and a value,
    as a square of that share of its area centred on it, TILE_FILL of its side at full size, in
    its value's colour (`tile_colours`), the values running from span[0] to span[1]."""
    from matplotlib.collections import PolyCollection
    x, y, values, size = grid
    s, v = np.nan_to_num(np.asarray(size, float), nan=0.0), np.asarray(values, float)
    on = (s > 0) & np.isfinite(v)
    gx, gy = np.meshgrid(x, y)
    half = TILE_FILL * np.sqrt(s[on])[:, None] * np.array(step) / 2
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    verts = np.c_[gx[on], gy[on]][:, None, :] + corners[None] * half[:, None, :]
    # n odd, so a value of 0.5 is the base
    colours = tile_colours(field, kits, t, n=257)
    at = np.clip((v[on] - span[0]) / (span[1] - span[0]), 0.0, 1.0)
    face = colours[np.round(at * (len(colours) - 1)).astype(int)]
    return ax.add_collection(PolyCollection(verts, facecolors=face, edgecolors="none",
                                            zorder=ZORDER), autolim=False)


def key(legend: Legend, field: Surface, ctx: Context, kits: Mapping[str, Kit] | None, what: str,
        theme: Theme | None = None, surface: str = "stage", ends: tuple[str, str] | None = None,
        ax: Axes | None = None) -> None:
    """The field's colour bar in the legend, laid over the colour it sits on, its ends named by
    `ends`, else by the field's own (`Surface.ends`), else for a two-team field by the teams'
    short names on the match sheet, and after it a patch of its shade at its darkest, in the
    field's own words for it. A tiled field's bar is its tiles' colours, followed by a square for
    each of its size samples (`Surface.key`), as large as on the pitch of `ax`."""
    t = current(theme)
    if ends is None:
        ends = field.ends or (_names(field, ctx) if field.teams else ("Low", "High"))
    if field.size is None:
        from matplotlib.colors import ListedColormap, to_hex
        under = None if surface == "stage" else t.palette.surfaces[surface]
        rows = table(field, kits, t, surface)
        legend.ramp(ListedColormap(rows[int(field.floor * (len(rows) - 1)):], name="surface"),
                    *ends, what, under=under)
        if field.shade is not None and field.shade_style != "cut":
            *rgb, alpha = shade_colormap(field.shade_style, t, surface)(1.0)
            legend.swatch(style.over(to_hex(rgb), alpha, t.palette.surfaces[surface]),
                          field.shaded, "patch", layer=t.muted())
        return
    from matplotlib.colors import ListedColormap
    legend.ramp(ListedColormap(tile_colours(field, kits, t), name="tiles"), *ends, what)
    if not field.key:
        return
    if ax is None:
        raise ValueError("a tile's size is keyed as large as on the pitch: pass its axes")
    x, y, *_ = _ascending(field)
    cell = min(_step(x, "x"), _step(y, "y")) * points_per_metre(ax)
    for words, share in field.key.items():
        legend.square(base(t), words, TILE_FILL * cell * float(np.sqrt(share)))


def _shirts(field: Surface, kits: Mapping[str, Kit] | None) -> tuple[str, str]:
    if kits is None or field.teams is None:
        raise ValueError("a two-team field in the 'kit' style needs its teams and the match's "
                         "kits (trackviz.kitcolours.match_kits)")
    return kits[field.teams[0]].shirt, kits[field.teams[1]].shirt


def _names(field: Surface, ctx: Context) -> tuple[str, str]:
    """The short names the match sheet gives the field's two teams, or the teams' own names."""
    left, right = (ctx.match.sheet.get(f"{team}_team", {}).get("short_name", team)
                   for team in field.teams or ("", ""))
    return left, right


def _ascending(field: Surface) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None,
                                        np.ndarray | None]:
    """The cell centres in ascending order, and the values, the sizes and the shade turned to
    match."""
    x, y = np.asarray(field.x, float), np.asarray(field.y, float)
    grids = [None if g is None else np.asarray(g, float if k else None)
             for k, g in enumerate((field.values, field.size, field.shade))]
    if len(x) > 1 and x[1] < x[0]:
        x, grids = x[::-1], [g if g is None else g[:, ::-1] for g in grids]
    if len(y) > 1 and y[1] < y[0]:
        y, grids = y[::-1], [g if g is None else g[::-1] for g in grids]
    return x, y, *grids


def _step(a: np.ndarray, axis: str) -> float:
    """The even spacing of the cell centres along one axis, which an image needs."""
    if len(a) < 2:
        raise ValueError(f"a surface needs two cells or more along {axis}")
    d = np.diff(a)
    if not np.allclose(d, d[0], rtol=1e-6, atol=1e-9):
        raise ValueError(f"the cell centres along {axis} are not evenly spaced")
    return float(d[0])
