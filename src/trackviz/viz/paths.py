"""The Paths renderer: any layer's trajectories drawn as the 3D viewer draws a run, so a trail reads
the same in a figure, a video frame and the viewer.

Each path, a player's points or each of his paths where they carry one (`Paths.keys`), up to the
context's frame is a comet, thin and faint at its tail and full at its head, its widths and
opacities the viewer's (`trackviz.style.COMET_M`), over an underlay in the ink that reads where its
colour does not hold 3:1 on the surface, none in a muted theme (`Theme.case`). What comes after
the frame, what the player did next, is a faded comet of its own, thin at the player and widening
to a round end. A point that carries a velocity at the frame gets an arrow from the player's
centre to where the player would be ARROW_S seconds later at that velocity. A bold path
(`Paths.bold`) is `style.BOLD` times as wide, its arrow too, and what came next is drawn at
`style.BOLD_AHEAD_ALPHA`. A path's strength, where its points carry one, scales every opacity it
is drawn at, its underlay's and its arrow's included. Points are joined by the viewer's Catmull-Rom
curve, STEPS samples per frame.

A 2D token is far wider than the body the viewer draws (`trackviz.viz.players.TOKEN_M`), and it
hides the last metre of every trail, the comet's boldest. So each comet's profile runs from its
tail to where the path meets the token's edge, and the faded one's from there to its end: what
shows is the shape the viewer shows beside its avatar. `token=0` runs them to the centre.

matplotlib cannot shade opacity along a shape: Gouraud triangles drop it, and strips of polygons
leave seams or drift as their opacities compose in 8 bits. So a comet is an image of its exact
opacity, each pixel's read off the nearest point of the path, clipped by the comet's vector
outline, whose edge Agg antialiases. Dashed means not real: an estimated or a moved path is cut
into the theme's dashes, an arrow drawn as an outline.

    (out,) = layers.run(layers.get("movement"), ctx)
    paths.draw(c.ax, out, ctx, players.player_colours(ctx, kits), c.theme)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import style
from ..layers import Context, Paths
from .players import TOKEN_M
from .theme import LINESTYLES, Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.patches import Polygon

# Seconds of travel an arrow spans, rounded from the 0.93 s of the quiver this standard grew from;
# its shaft as wide as the comet's head, and its head 3.5 and 4 shafts wide and long, as there
ARROW_S, ARROW_M = 1.0, (0.30, 1.05, 1.20)
STEPS, OVERSAMPLE = 4, 2
# how far past a comet's widest point its pixels are searched: from 4 on, the figures of the
# movement, the runs and a map of 277 runs came out the same to the pixel as with no bound, and
# not from 2, so twice the 4
REACH_PX = 8
_REAL = ("measured", "provider model", "derived")


def draw(ax: Axes, paths: Paths, ctx: Context, colours: pd.DataFrame | None = None,
         theme: Theme | None = None, surface: str = "stage", token: float = TOKEN_M) -> list:
    """Every path of `paths` on `ax`, in metres: its comet into the context's frame, the faded
    comet after it, and its arrow. `colours` is `players.player_colours`'s table, which the "kit"
    style draws each path in; any other style is a palette role. `surface` is what the paths sit
    on, the stage or the turf, and `token` the width of the token each path ends under. Returns
    the artists, so a video frame can replace them."""
    t = current(theme)
    bg = t.palette.surfaces[surface]
    shade = path_colours(paths, colours, t)
    real = (paths.provenance or "measured") in _REAL
    k = style.BOLD if paths.bold else 1.0
    widths, under = tuple(np.multiply(style.COMET_M, k)), tuple(np.multiply(style.UNDER_M, k))
    ahead_alpha = style.BOLD_AHEAD_ALPHA if paths.bold else style.AHEAD_ALPHA
    dash = None if real else np.multiply(LINESTYLES["estimated"][1], widths[1])
    per_px = pixels_per_unit(ax, t.dpi)
    now, r = int(ctx.frame["frame_id"]), token / 2
    arts = []
    for _, g in paths.points.groupby(paths.keys, sort=False):
        pid = g["player_id"].iloc[0]
        g = g.sort_values("frame_id", kind="stable")
        f, xy = g["frame_id"].to_numpy(), g[["x", "y"]].to_numpy(float)
        if not (f <= now).any():
            continue
        colour, case = shade[pid], t.case(shade[pid], bg)
        s = float(g["strength"].iloc[0]) if "strength" in g else 1.0
        fade = tuple(np.multiply(ahead_alpha, s))
        at = int(np.flatnonzero(f <= now)[-1])
        centre = xy[at]
        past, ahead = _curve(xy[:at + 1]), _curve(xy[at:])
        arts += _comet(ax, past, centre, r, colour, case, per_px, dash, widths, under, s)
        arts += _ahead(ax, ahead, centre, r, colour, per_px, dash, widths, fade)
        if {"vx", "vy"} <= set(g.columns) and f[at] == now:
            arts += _arrow(ax, centre, g[["vx", "vy"]].to_numpy(float)[at], r, colour, case, real,
                           tuple(np.multiply(ARROW_M, k)), s)
    return arts


def path_colours(paths: Paths, colours: pd.DataFrame | None, t: Theme) -> dict:
    """Each player's colour, by player_id: the shirt for the "kit" style, else the role's;
    `colours` is `players.player_colours`'s table."""
    ids = paths.points["player_id"].unique()
    if paths.style != "kit":
        return dict.fromkeys(ids, t.colour(paths.style))
    if colours is None:
        raise ValueError("a path in the 'kit' style needs the players' colours "
                         "(trackviz.viz.players.player_colours)")
    shirts = colours.set_index("player_id")["shirt"].reindex(ids)
    return {pid: t.palette.tone(s) for pid, s in shirts.items()}


def pixels_per_unit(ax: Axes, dpi: float) -> float:
    """Image pixels per data unit at `dpi`, OVERSAMPLE times the saved figure's, on equal axes."""
    (x0, _), (x1, _) = ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
    return abs(x1 - x0) / ax.figure.dpi * dpi * OVERSAMPLE


def _curve(xy: np.ndarray) -> np.ndarray:
    """The viewer's Catmull-Rom through the points, STEPS samples a frame, ends held, and no two
    samples in a row alike. A sample can still sit between two that coincide, where a player
    turns back on his own line, and `ribbon` gives it a direction."""
    n = len(xy)
    if n < 2:
        return xy
    i = np.repeat(np.arange(n - 1), STEPS)
    u = np.tile(np.arange(STEPS) / STEPS, n - 1)[:, None]
    p0, p1, p2, p3 = xy[np.maximum(i - 1, 0)], xy[i], xy[i + 1], xy[np.minimum(i + 2, n - 1)]
    out = np.vstack([0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                            + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3), xy[-1:]])
    return out[np.r_[True, np.hypot(*np.diff(out, axis=0).T) > 1e-9]]


def _arc(p: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def _edge(p: np.ndarray, centre: np.ndarray, r: float, last: bool) -> float | None:
    """The arc length at which `p` crosses the circle of radius `r` about `centre`: the last time
    it is outside (`last`) or the first, interpolated; None when it never leaves the circle."""
    d, s = np.hypot(*(p - centre).T), _arc(p)
    out = np.flatnonzero(d >= r)
    if not len(out):
        return None
    k = out[-1] if last else out[0]
    j = k + 1 if last else k - 1
    if not 0 <= j < len(p):
        return float(s[k])
    w = (d[k] - r) / (d[k] - d[j]) if d[k] != d[j] else 0.0
    return float(s[k] + w * (s[j] - s[k]))


def _comet(ax: Axes, p: np.ndarray, centre: np.ndarray, r: float, colour: str, case: str | None,
           per_px: float, dash: np.ndarray | None, widths: tuple[float, float],
           under: tuple[float, float], strength: float = 1.0) -> list:
    """The path into the frame: its profile from the tail to the token's edge, `widths` wide,
    held full under the token, over the underlay `under` wide where the colour needs one, at
    `strength` of its opacities."""
    cut = _edge(p, centre, r, last=True) if len(p) > 1 else None
    if not cut:
        return []
    frac = np.clip(_arc(p) / cut, 0, 1)
    arts = []
    if case:
        arts += ribbon(ax, p, frac, under, style.COMET_ALPHA, case, per_px, 2.9, dash=dash,
                       share=style.UNDER_SHARE * strength)
    return arts + ribbon(ax, p, frac, widths, style.COMET_ALPHA, colour, per_px, 3.0, dash=dash,
                         share=strength)


def _ahead(ax: Axes, p: np.ndarray, centre: np.ndarray, r: float, colour: str, per_px: float,
           dash: np.ndarray | None, widths: tuple[float, float],
           fade: tuple[float, float]) -> list:
    """What came after the frame: `fade`'s opacities, from the token's edge to a round end."""
    cut = _edge(p, centre, r, last=False) if len(p) > 1 else None
    if cut is None:
        return []
    s = _arc(p)
    frac = np.clip((s - cut) / max(s[-1] - cut, 1e-9), 0, 1)
    return ribbon(ax, p, frac, widths, fade, colour, per_px, 3.0, dash=dash, end=widths[1] / 2)


def ribbon(ax: Axes, p: np.ndarray, frac: np.ndarray, widths: tuple[float, float],
           alphas: tuple[float, float], colour: str, per_px: float, zorder: float,
           dash: np.ndarray | None = None, end: float = 0.0, share: float = 1.0) -> list:
    """A comet along `p` (n, 2) in data units: at each point, `frac` in [0, 1] sets its width
    between `widths` and its opacity between `alphas`, times `share`. The image of that opacity,
    `per_px` pixels a unit, is clipped by the outline, with a round end of radius `end` and cut
    into `dash` (on, off) lengths when given. A pixel's nearest point is searched only REACH_PX
    pixels past the widest point, beyond which the outline clips every pixel away, so the mostly
    empty box of a long path takes no search. The legend draws its keys with it."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    tangent = np.gradient(p, axis=0)
    length = np.hypot(*tangent.T)
    # a sample between two that coincide, where the path turns back on itself, has no direction
    # of its own and takes the next sample's that has one, or the last's
    has = np.flatnonzero(length > 0)
    if not has.size:
        return []
    nearest = has[np.minimum(np.searchsorted(has, np.arange(len(p))), len(has) - 1)]
    tangent = tangent[nearest] / length[nearest][:, None]
    half = (widths[0] + (widths[1] - widths[0]) * frac)[:, None] / 2
    normal = np.c_[-tangent[:, 1], tangent[:, 0]] * half
    left, right = p + normal, p - normal
    quads = np.stack([left[:-1], left[1:], right[1:], right[:-1]], 1)
    s = _arc(p)
    if dash is not None:
        mid = (s[:-1] + s[1:]) / 2
        quads = quads[mid % dash.sum() < dash[0]]
    # Agg fills a clip path by non-zero winding: where the path folds back, a quad wound the other
    # way would cut a hole, so every quad is turned counter-clockwise
    x, y = quads[..., 0], quads[..., 1]
    flip = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1) < 0
    quads[flip] = quads[flip, ::-1]
    parts = [Path(np.vstack([q, q[:1]]), closed=True) for q in quads]
    if end:
        parts.append(Path.circle(p[-1], end))
    if not parts:
        return []
    outline = Path.make_compound_path(*parts)
    (x0, y0), (x1, y1) = outline.get_extents().get_points()
    nx, ny = (max(int(np.ceil((b - a) * per_px)), 1) for a, b in ((x0, x1), (y0, y1)))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) / per_px, y0 + (np.arange(ny) + 0.5) / per_px)
    # each pixel takes the profile of the nearest point of the path, half a pixel apart, as the
    # viewer's shader reads its fragment's; pixels just outside feed the clip's antialiased edge
    dense = np.arange(0, s[-1] + 0.5 / per_px, 0.5 / per_px)
    along = np.c_[np.interp(dense, s, p[:, 0]), np.interp(dense, s, p[:, 1])]
    nearest = cKDTree(along).query(np.c_[gx.ravel(), gy.ravel()],
                                   distance_upper_bound=max(widths) / 2 + REACH_PX / per_px)[1]
    nearest = np.minimum(nearest, len(dense) - 1)
    rgba = np.empty((ny, nx, 4))
    rgba[..., :3] = style.srgb([colour])[0]
    rgba[..., 3] = share * (alphas[0] + (alphas[1] - alphas[0])
                            * np.interp(dense, s, frac)[nearest].reshape(ny, nx))
    im = ax.imshow(rgba, extent=(x0, x0 + nx / per_px, y0, y0 + ny / per_px), origin="lower",
                   interpolation="bilinear", zorder=zorder, aspect="auto")
    im.set_clip_path(outline, ax.transData)
    return [im]


def _arrow(ax: Axes, centre: np.ndarray, v: np.ndarray, r: float, colour: str, case: str | None,
           real: bool, sizes: tuple[float, float, float], strength: float = 1.0) -> list:
    """The velocity as an arrow `sizes` wide (`arrow`) from the centre to ARROW_S seconds of
    travel; nothing when it ends under the token or the velocity is missing."""
    speed = float(np.hypot(*v))
    length = speed * ARROW_S
    if not np.isfinite(speed) or length <= r:
        return []
    return [arrow(ax, centre, v / speed, length, sizes, colour, case, real, 3.5, strength)]


def arrow(ax: Axes, start: np.ndarray, u: np.ndarray, length: float,
          sizes: tuple[float, float, float], colour: str, case: str | None, real: bool,
          zorder: float, strength: float = 1.0) -> Polygon:
    """An arrow from `start` along the unit vector `u`, `length` long, its shaft, head width and
    head length `sizes`, in data units: filled at `strength` of the comet's full opacity and edged
    in `case` at `strength`, or a dashed outline when it is not real. The legend draws its key
    with it."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Polygon
    shaft, head_w, head_l = sizes
    n = np.array([-u[1], u[0]])
    base = start + u * (length - min(head_l, length))
    xy = [start + n * shaft / 2, base + n * shaft / 2, base + n * head_w / 2, start + u * length,
          base - n * head_w / 2, base - n * shaft / 2, start - n * shaft / 2]
    face = (*style.srgb([colour])[0], style.COMET_ALPHA[1] * strength)
    edge = to_rgba((case or "none") if real else colour, strength)
    return ax.add_patch(Polygon(xy, closed=True, fill=real, facecolor=face, edgecolor=edge, lw=0.6,
                                linestyle="solid" if real else (0, (4, 3)), joinstyle="miter",
                                zorder=zorder))
