"""The timeline renderer: a strip under the pitch, as wide as it, on the match's clock, where a
value per frame is drawn as a curve and the match's own marks fall.

A "window" strip is the 10 s before the drawn frame and the 5 s after it (BEFORE_S, AFTER_S),
within its half, the same span in every figure so two read alike: each layer's value per frame a
curve, solid up to the frame and faded after it, what happened next, as a path's comet is
(`trackviz.style.AHEAD_ALPHA`), a gap where the frame has no value; the team on the ball, by the
phases, a bar in its shirt along the floor; the drawn frame a rule with a dot on the curve; and the
clock at both ends. A "half" strip is the drawn frame's half: the bar, the goals and the drawn
frame's rule. A strip can also span a pair of frames of one's own, a video's passage, drawn as a
window is. On any, a preset's events (`trackviz.presets`) are ticks where they start, and a moment
between two tracked frames, a video's, puts the rule and the dot between them. The canvas leaves
STRIP_IN for it under the pitch (`trackviz.viz.canvas`), and its keys go to the legend.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import style
from ..io.skillcorner import FPS
from ..kitcolours import Kit
from ..layers import Context, PerFrame, run
from .furniture import Legend, ink
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..layers import Layer
    from ..scene import Scene

STRIP_IN = 0.70          # the strip's height, its curve, its bar and its clock, set by eye
BEFORE_S, AFTER_S = 10.0, 5.0
SPANS = ("window", "half")
BAR_PT, CURVE_PT, FILL_ALPHA = 2.4, 1.6, 0.18   # set by eye on the mock-ups of both modes


def span(scene: Scene, frame_id: int, kind: str | tuple[int, int] = "window") -> tuple[int, int]:
    """The first and last frame a strip of `kind` shows round `frame_id`, inside its half: one of
    SPANS, or a pair of tracked frames of that half, first to last, which it returns."""
    f = scene.frames
    if not isinstance(kind, str):
        first, last = (int(v) for v in kind)
        if not (first in f.index and last in f.index and first <= frame_id <= last
                and f.loc[first, "period"] == f.loc[last, "period"] == f.loc[frame_id, "period"]):
            raise ValueError(f"a strip's own span is two tracked frames of one half, the drawn "
                             f"frame {frame_id} between them, not {kind!r}")
        return first, last
    if kind not in SPANS:
        raise ValueError(f"a timeline spans {' or '.join(SPANS)} or a pair of frames, not "
                         f"{kind!r}")
    half = f.index[f["period"] == f.loc[frame_id, "period"]]
    if kind == "half":
        return int(half.min()), int(half.max())
    return (max(int(half.min()), frame_id - round(BEFORE_S * FPS)),
            min(int(half.max()), frame_id + round(AFTER_S * FPS)))


def series(scene: Scene, layer: Layer, first: int, last: int,
           prepare: Callable[[Context], Context] = lambda ctx: ctx) -> pd.Series:
    """The layer's first value per frame on every tracked frame from `first` to `last`, each
    context passed through `prepare` as the figure's is; NaN where it gives none."""
    idx = scene.frames.index
    out = {}
    for f in idx[(idx >= first) & (idx <= last)]:
        got = [o for o in run(layer, prepare(scene.at(int(f)))) if isinstance(o, PerFrame)]
        out[int(f)] = got[0].value if got else np.nan
    return pd.Series(out, dtype=float)


def key(legend: Legend, o: PerFrame, words: str, theme: Theme | None = None) -> None:
    """A curve's key under `words`, as a path's is: the line up to the drawn frame, "So far",
    and the faded one after it, "Next"."""
    t = current(theme)
    colour = curve_colour(o, t)
    legend.heading(words)
    legend.swatch(colour, "So far", layer=t)
    legend.swatch(style.mix(colour, t.palette.stage, 1 - style.AHEAD_ALPHA[1]), "Next", layer=t)


def keys(legend: Legend, preset_words: str | None, goals: bool,
         theme: Theme | None = None, heading: str = "The half") -> None:
    """The strip's own keys under `heading`, a preset's marks and the goals; the bar of the team
    on the ball is in the shirts the score bug keys in the header."""
    t = current(theme)
    if not (preset_words or goals):
        return
    legend.heading(heading)
    if preset_words:
        legend.swatch(t.palette.ink, preset_words)
    if goals:
        legend.swatch(t.palette.ink, "Goal", kind="dot")


def draw(fig: Figure, box: tuple[float, float, float, float], scene: Scene, frame_id: float,
         first: int, last: int, curves: Sequence[tuple[PerFrame, pd.Series, Theme]],
         kits: dict[str, Kit], marked: Sequence[int] = (), goals: bool = False,
         theme: Theme | None = None) -> Axes:
    """The strip in `box` (left, bottom, width, height in inches) from `first` to `last`: each
    curve, an output with its series and the theme it is drawn in; the team on the ball as a bar
    in its shirt; the frames of `marked` as ticks; the goals, with `goals`; the drawn frame's rule,
    between two frames for a moment between them, a video's; and the clock at both ends. Returns
    its axes, in points."""
    t = current(theme)
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([box[0] / fw, box[1] / fh, box[2] / fw, box[3] / fh])
    ax.set_axis_off()
    w, h = box[2] * 72, box[3] * 72
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    cap = t.font("caption")
    pad = 0.35 * t.size
    floor = pad + ink("H", cap)[3] + 0.4 * t.size + BAR_PT + 2.0
    top = h - 1.0
    frames = np.arange(first, last + 1)

    def x(f: np.ndarray | float) -> np.ndarray:
        return (np.asarray(f, float) - first) / max(last - first, 1) * w

    side = {v: k for k, v in scene.match.team_ids.items()}
    on = np.array([side.get(scene.in_possession(int(f))) for f in frames], dtype=object)
    # the shirts at one lightness that reads on the stage, as the kit style's marks draw them
    ends = style.team_ends(kits["away"].shirt, kits["home"].shirt, t.palette)
    shirt = dict(zip(("away", "home"), ends or (kits["away"].shirt, kits["home"].shirt)))
    for s in ("home", "away"):
        ax.fill_between(x(frames), floor - BAR_PT - 1.0, floor - 1.0, where=on == s, step="mid",
                        color=t.palette.tone(shirt[s]), lw=0, zorder=2)
    for k, (o, values, lt) in enumerate(curves):
        _curve(ax, o, values.reindex(frames), frame_id, x, floor, top, lt, w, ticks=k == 0)
    for f in marked:
        if first <= f <= last:
            ax.plot([x(f)] * 2, [floor - BAR_PT - 2.0, floor + 0.35 * (top - floor)],
                    color=t.palette.ink, lw=1.0, zorder=4, solid_capstyle="butt")
    if goals:
        g = scene.marks[(scene.marks["kind"] == "goal")
                        & scene.marks["frame_start"].between(first, last)]["frame_start"]
        ax.scatter(x(g.to_numpy()), np.full(len(g), floor + 0.55 * (top - floor)), s=18,
                   color=t.palette.ink, edgecolors=t.palette.stage, linewidths=0.6, zorder=5)
    ax.plot([x(frame_id)] * 2, [floor - BAR_PT - 2.0, top], color=t.palette.ink, lw=0.8,
            zorder=6)
    muted = cap | {"color": t.palette.mute}
    ax.text(0, pad, scene.clock(first), ha="left", va="bottom", **muted)
    ax.text(w, pad, scene.clock(last), ha="right", va="bottom", **muted)
    return ax


def curve_colour(o: PerFrame, t: Theme) -> str:
    """A curve's colour: its role's, or the neutral ink for a value that names none."""
    return t.palette.ink if o.style == "default" else t.colour(o.style)


def _curve(ax: Axes, o: PerFrame, values: pd.Series, now: float,
           x: Callable[[np.ndarray], np.ndarray], floor: float, top: float, t: Theme, w: float,
           ticks: bool) -> None:
    """One value per frame as a curve between `floor` and `top`, 0 at the floor or, for a
    quantity where less means more (`PerFrame.rising` False), at the top; past the axis's end a
    value sits on its far edge. The first curve writes its axis's values at the right end. A
    moment `now` between two frames splits the curve there, on the line between them."""
    from matplotlib.ticker import MaxNLocator
    v = values.to_numpy(float)
    vmax = o.vmax or (np.nanmax(v) if np.isfinite(v).any() else 1.0)
    share = np.clip(v / vmax, 0, 1)
    y = floor + (share if o.rising else 1 - share) * (top - floor)
    f = values.index.to_numpy(float)
    k = int(np.searchsorted(f, now))
    if 0 < k < len(f) and f[k] != now:
        f, y = np.insert(f, k, now), np.insert(y, k, np.interp(now, f[k - 1:k + 1],
                                                               y[k - 1:k + 1]))
    colour = curve_colour(o, t)
    if ticks:
        cap = t.font("caption") | {"color": t.palette.mute}
        for s in MaxNLocator(3).tick_values(0, vmax)[1:]:
            if s >= vmax:
                continue
            at = floor + (s / vmax if o.rising else 1 - s / vmax) * (top - floor)
            ax.plot([0, w], [at, at], color=t.palette.rule, lw=0.5, zorder=1)
            ax.text(w, at + 1.0, f"{s:g} {o.unit}".strip(), ha="right", va="bottom", **cap)
    for part, alpha in ((f <= now, 1.0), (f >= now, style.AHEAD_ALPHA[1])):
        yy = np.where(part, y, np.nan)
        ax.fill_between(x(f), floor, yy, where=np.isfinite(yy), color=colour,
                        alpha=FILL_ALPHA * alpha, lw=0, zorder=2)
        ax.plot(x(f), yy, color=colour, lw=CURVE_PT, alpha=alpha, zorder=3,
                solid_capstyle="round")
    at = y[f == now]
    if at.size and np.isfinite(at[0]):
        ax.scatter([x(now)], [at[0]], s=22, color=colour, edgecolors=t.palette.stage,
                   linewidths=0.8, zorder=7)
