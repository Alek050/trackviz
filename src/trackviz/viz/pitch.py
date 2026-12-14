"""The pitch a 2D figure is drawn on: mplsoccer's `skillcorner` pitch, in metres from the centre
spot, at the match's own length and width, its markings fixed by Law 1 whatever the size, and its
lines at their real width, so a figure and the 3D viewer show one pitch at one scale.

Two looks. Flat: the stage, with lines in the faintest grey of the scale that holds 3:1 on it. Turf:
the viewer's two mowing greens in 5.25 m bands and chalk lines, for figures that sit beside the
viewer or the broadcast. A palette's `lines` and a theme's `lines_alpha` set the lines' colour and
opacity, and their width stays the real one. Positions are never clipped to the pitch, which players
leave at throw-ins and corners, so the axes keep PAD_M of room around it; a window shows a half of
it or a box of one's own (`view`), lying as tracked or upright with a goal on top
(`trackviz.viz.turn`). A grid adds the provider's channels and thirds, fainter than the lines.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from .. import style
from . import turn as turned
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from mplsoccer import Pitch

# Law 1's lines, at most 12 cm and drawn at that in the viewer; room around the pitch for players
# and a ball off it; the viewer's mowing bands and chalk (page.html, the pitch's canvas)
LINE_M, PAD_M, STRIPE_M, CHALK = 0.12, 3.0, 5.25, "#f6f6ee"
# The provider's channels split at the goal area's and the penalty area's sides and its thirds at
# a sixth of the length (docs/research/checks/channels_thirds.py); the grid is drawn at GRID_ALPHA
# of the lines' opacity, so it reads as a guide and never as a marking (set by eye)
GRID_ALPHA = 0.5
Box = tuple[float, float, float, float]
Window = Literal["left", "right"] | Box | None
Grid = bool | Literal["channels", "thirds"]


def line_colour(p: style.Palette, turf: bool = False) -> str:
    """The lines' colour: the palette's `lines` when it gives one, else chalk on the turf and, on
    the stage, the faintest grey of the scale that holds 3:1 on it, so the markings read and
    recede."""
    if p.lines or turf:
        return p.lines or CHALK
    return min((g for g in style.GREYS.values() if style.contrast(g, p.stage) >= 3),
               key=lambda g: style.contrast(g, p.stage))


def points_per_metre(ax: Axes) -> float:
    """How many points one metre of pitch takes across `ax`, read off its width and its limits,
    so it holds for a window of the pitch as for the whole."""
    x0, x1 = ax.get_xlim()
    return ax.get_position().width * ax.figure.get_figwidth() * 72 / abs(x1 - x0)


def view(length: float, width: float, window: Window = None) -> Box:
    """What a figure shows, (x0, x1, y0, y1) in metres from the centre spot: the whole pitch with
    PAD_M round it, the "left" or "right" half with PAD_M round its lines, the halfway line's
    included, or a box of one's own."""
    xs, ys = (-length / 2 - PAD_M, length / 2 + PAD_M), (-width / 2 - PAD_M, width / 2 + PAD_M)
    if window is None:
        return (*xs, *ys)
    if window in ("left", "right"):
        return (xs[0], PAD_M, *ys) if window == "left" else (-PAD_M, xs[1], *ys)
    if isinstance(window, str) or len(window) != 4 or not (
            window[0] < window[1] and window[2] < window[3]):
        raise ValueError(f"a window is 'left', 'right' or (x0, x1, y0, y1) in metres, x0 < x1 "
                         f"and y0 < y1, not {window!r}")
    x0, x1, y0, y1 = map(float, window)
    return x0, x1, y0, y1


def rooms(length: float, width: float, box: Box) -> Box:
    """How far in from each edge of `box`, (left, bottom, right, top) in metres, the first line
    parallel to it runs, where one runs within PAD_M of it: the room round the flat pitch's lines
    that the layout lines up on; 0 on an edge that cuts through the pitch."""
    def first(edge: float, lines: tuple[float, ...], sign: int) -> float:
        return min((g for g in (sign * (line - edge) for line in lines) if 0 <= g <= PAD_M + 1e-9),
                   default=0.0)
    xs, ys = (-length / 2, 0.0, length / 2), (-width / 2, width / 2)
    x0, x1, y0, y1 = box
    return first(x0, xs, 1), first(y0, ys, 1), first(x1, xs, -1), first(y1, ys, -1)


def draw(ax: Axes, length: float, width: float, theme: Theme | None = None,
         turf: bool = False, window: Window = None, grid: Grid = False, turn: int = 0) -> Pitch:
    """The pitch on `ax`, which `trackviz.viz.canvas` sizes to the aspect of what it shows
    (`view`), flat or on turf, with the provider's `grid` (True, or "channels" or "thirds"
    alone), lying as tracked or, at a `turn` of 1 or -1, upright with that goal on top
    (`trackviz.viz.turn`). Returns mplsoccer's Pitch, or VerticalPitch upright, whose markings
    are the canonical tables' metres, symmetric under the turn."""
    from mplsoccer import Pitch, VerticalPitch
    if grid not in (False, True, "channels", "thirds"):
        raise ValueError(f"grid is True, False, 'channels' or 'thirds', not {grid!r}")
    t = current(theme)
    p = t.palette
    x0, x1, y0, y1 = turned.box(view(length, width, window), turn)
    ax.set_xlim(x0, x1)
    lw = LINE_M * points_per_metre(ax)
    pitch = (VerticalPitch if turn else Pitch)(
        pitch_type="skillcorner", pitch_length=length, pitch_width=width,
        pitch_color=p.turf if turf else p.stage, line_color=line_colour(p, turf), linewidth=lw,
        line_alpha=t.lines_alpha, line_zorder=1.5, goal_type="box", goal_alpha=t.lines_alpha,
        corner_arcs=True, pad_left=PAD_M, pad_right=PAD_M, pad_top=PAD_M, pad_bottom=PAD_M)
    pitch.draw(ax=ax)
    if turf:
        left, right = -length / 2 - PAD_M, length / 2 + PAD_M
        span = ax.axhspan if turn else ax.axvspan
        for k in range(int(np.floor(-PAD_M / STRIPE_M)), int(np.ceil((right - left) / STRIPE_M))):
            a = -length / 2 + k * STRIPE_M
            lo, hi = max(a, left), min(a + STRIPE_M, right)
            if k % 2 and lo < hi:
                span(*sorted((turn or 1) * e for e in (lo, hi)), color=p.turf_dark, lw=0,
                     zorder=0.5)
    if grid:
        _grid(ax, pitch, lw, line_colour(p, turf), t.lines_alpha * GRID_ALPHA, grid, turn)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    return pitch


def _grid(ax: Axes, pitch: Pitch, lw: float, colour: str, alpha: float, which: Grid,
          turn: int = 0) -> None:
    """The channels along the pitch, goal line to goal line, and the thirds across it, touchline
    to touchline, just under the lines, each tagged "grid", turned as the pitch is."""
    d = pitch.dim
    kw = {"color": colour, "lw": lw, "alpha": alpha, "zorder": 1.4, "gid": "grid",
          "solid_capstyle": "butt"}
    segments = []
    if which in (True, "channels"):
        segments += [((d.left, d.right), (y, y)) for y in (
            d.six_yard_bottom, d.six_yard_top, d.penalty_area_bottom, d.penalty_area_top)]
    if which in (True, "thirds"):
        segments += [((x, x), (d.bottom, d.top)) for x in (d.left / 3, d.right / 3)]
    for xs, ys in segments:
        ax.plot(*turned.point(np.array(xs, float), np.array(ys, float), turn), **kw)
