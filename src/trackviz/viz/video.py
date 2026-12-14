"""The video: a passage of a match, or an annealing's search step by step, as an mp4 of the
package's standard figure, frame after frame.

The models run on the tracking's own frames, FPS a second, and on nothing else. The video plays at
`fps`, FPS_OUT by default, so between two tracked frames it draws fps / FPS - 1 more, for display
only: the players and the ball where a straight line between the two frames puts them
(`between`), and each layer's outputs carried from one frame to the next by output type (`tween`),
since the renderers know only the six types. A player on one frame and not the next stands where
the first has him, and a gap in the tracking is held, never crossed. With `note=True` the caption
says so (NOTES); off by default, since the caption credits the models.

Every frame is `trackviz.viz.canvas.figure` with one size, one legend place, one title, one caption
and one timeline for the whole clip, so nothing jumps from one frame to the next: the strip spans
the passage and its rule moves with the clock, the carrier's ring is keyed throughout where anyone
carries the ball, and a field or a number's ring whose top the layer sets frame by frame takes the
clip's largest, so a value keeps its colour or its width from one frame to the next. On a tracked
frame the video's frame is that figure with those settings, pixel for pixel (tests/test_video.py).

The frames are drawn in `jobs` processes, each the same as drawn in one, and written through ffmpeg
with libx264 at crf 18, yuv420p and even dimensions, which needs ffmpeg on the PATH.

    clip = video.passage(scene, 28063, 28213, [layers.get("pitch_control")])
    video.write(clip, "clip.mp4")
    video.write(video.search(annealing.suggest(scene.at(28163))), "search.mp4")

    python -m trackviz.viz.video passage MATCH FIRST LAST pitch_control movement --out clip.mp4
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from .. import events, presets
from ..io.skillcorner import FPS
from ..layers import (Context, Layer, Mark, Marks, Output, Paths, PerFrame, PerPair, PerPlayer,
                      Surface, run)
from ..maps import Map
from ..scene import Scene
from . import canvas
from . import timeline as viz_timeline
from .theme import Theme, current

if TYPE_CHECKING:
    from ..annealing import Suggestion

FPS_OUT = 30
DPI = 144                   # 1080 pixels for a figure 7.5 in tall, a slide's (canvas.SIZES)
CODEC, CRF, PIXELS = "libx264", 18, "yuv420p"
CHUNK = 6                   # the video's frames a task draws
# a drawing process's peak, which stayed under it on the clip measured
WORKER_GIB = 1.0
# a search's pace, set by eye: the frame it started from and the suggestion held, a step reached
HOLD_S, STEP_S = 1.0, 0.2
NOTES = {"passage": "Shown at {fps} fps, the frames between the tracking's {source:g} a second "
                    "interpolated",
         "search": "Each step of the search in turn, drawn on a straight line from one to the "
                   "next"}


class Spec(NamedTuple):
    """What a frame's figure reads of a layer that the clip has already run, whether it is drawn
    whole whoever the figure is drawn for (`Layer.whole`) included."""

    name: str
    provenance: str
    recomputes: bool
    whole: bool = False


@dataclass(frozen=True, eq=False)
class Key:
    """A frame the models ran on: its context, each layer's outputs on it, what each leaves out
    of a moved frame (`Layer.absent`), and the legend's lines with no key (`canvas.figure`'s
    `notes`)."""

    context: Context
    outputs: tuple[tuple[Output, ...], ...]
    absent: tuple[tuple[str, ...], ...]
    notes: Mapping[str, Sequence[tuple[str, str]]] | None = None


@dataclass(frozen=True, eq=False)
class Clip:
    """A video ready to draw. `keys` are the frames the models ran on, in order, and `ticks` the
    video's frames, each (i, j, u): u of the way from key i to key j. `scene` is the match cut to
    the clip, `layers` what each frame's figure reads of its layers, `series` each layer's values
    per frame on the tracked frames, the strip's, `figure` the keywords every frame's figure
    shares, and `fps` the frames a second it plays at."""

    scene: Scene
    layers: tuple[Spec, ...]
    keys: tuple[Key, ...]
    ticks: tuple[tuple[int, int, float], ...]
    series: tuple[Mapping[int, tuple[Output, ...]], ...]
    figure: Mapping[str, object] = field(default_factory=dict)
    fps: int = FPS_OUT


class _Served(Layer):
    """A layer whose outputs the clip holds: the drawn frame's, and for the timeline each tracked
    frame's values per frame. It computes nothing, so no model sees a frame the video draws."""

    citation, licence, verdict = "", "", "IMPLEMENT"

    def __init__(self, spec: Spec, frame: pd.Series, now: tuple[Output, ...],
                 series: Mapping[int, tuple[Output, ...]], absent: tuple[str, ...]) -> None:
        self.name, self.provenance, self.recomputes, self.whole = spec
        self._frame, self._now, self._series, self._absent = frame, now, series, absent

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        if ctx.frame is not self._frame:
            return self._series.get(int(ctx.frame["frame_id"]), ())
        # `run` tagged the outputs of a moved frame moved, which only `run` may do, and does again
        return tuple(replace(o, provenance=None) if o.provenance == "moved" else o
                     for o in self._now)

    def absent(self, ctx: Context) -> tuple[str, ...]:
        return self._absent


# ── between two frames ────────────────────────────────────────────────────────────────────────


def _floats(a: object) -> np.ndarray:
    """`a` as floats, a missing value, NaN or pandas' NA, as NaN."""
    if hasattr(a, "to_numpy"):
        return a.to_numpy(float, na_value=np.nan)
    return np.asarray(np.nan if a is pd.NA else a, float)


def _lerp(a: object, b: object, u: float) -> np.ndarray:
    """`a` u of the way to `b` where both are finite, `a` elsewhere."""
    x, y = _floats(a), _floats(b)
    return np.where(np.isfinite(x) & np.isfinite(y), x + u * (y - x), x)


def between(a: Context, b: Context, u: float) -> Context:
    """The moment u of the way from frame `a` to frame `b`, for display only: each player on both
    where a straight line between them puts him, his velocities with him, a player on `a` alone
    where `a` has him, and the ball the same way, none where `a` has none. The frame's id is u of
    the way between the two, which a figure draws on `a`'s clock and score; the events are `a`'s,
    and the players moved on either are moved."""
    p = a.players.copy()
    q = b.players.set_index("player_id").reindex(p["player_id"])
    for c in p.columns:
        if c not in ("player_id", "frame_id") and c in q and p[c].dtype.kind == "f":
            # each column keeps its type: the cache holds float32
            p[c] = pd.Series(_lerp(p[c], q[c], u), index=p.index).astype(p[c].dtype)
    frame = a.frame.copy()
    for c in ("ball_x", "ball_y", "ball_z"):
        if c in frame and c in b.frame:
            frame[c] = float(_lerp(frame[c], b.frame[c], u))
    fa, fb = int(a.frame["frame_id"]), int(b.frame["frame_id"])
    if fb != fa:
        frame["frame_id"] = fa + u * (fb - fa)
    return replace(a, frame=frame, players=p, moved=a.moved | (b.moved if u else frozenset()))


def tween(a: Output, b: Output, u: float, frames: tuple[int, int] | None = None) -> Output:
    """Output `a` u of the way to `b`, its counterpart on the next frame drawn, for display only,
    by output type: a field's values, sizes and shade on the same cells, a number per player or
    per pair where both frames have it, a value per frame, and a mark's points where each mark is
    the same one on the next frame (`follows`), each on a straight line; a path's head carried
    from its point on the first frame to its point on the next, `frames` the two frames' ids. A
    boolean or a word, and anything the next frame does not match, stays as `a` has it."""
    if not u or type(a) is not type(b):
        return a
    if isinstance(a, Surface):
        if not (np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)):
            return a
        carried = {n: _lerp(getattr(a, n), getattr(b, n), u) for n in ("size", "shade")
                   if getattr(a, n) is not None and getattr(b, n) is not None}
        return replace(a, values=_lerp(a.values, b.values, u), **carried)
    if isinstance(a, PerPlayer):
        v = a.values
        if pd.api.types.is_bool_dtype(v.dtype) or not pd.api.types.is_numeric_dtype(v.dtype):
            return a
        return replace(a, values=pd.Series(_lerp(v, b.values.reindex(v.index), u), index=v.index,
                                           name=v.name))
    if isinstance(a, PerPair):
        p, keys = a.pairs.copy(), ["from_id", "to_id"]
        q = b.pairs.drop_duplicates(keys).set_index(keys).reindex(pd.MultiIndex.from_frame(p[keys]))
        for c in ("value", "strength"):
            if c in p and c in q:
                p[c] = _lerp(p[c], q[c], u)
        return replace(a, pairs=p)
    if isinstance(a, PerFrame):
        return replace(a, value=float(_lerp(a.value, b.value, u)))
    if isinstance(a, Marks):
        if not follows(a.marks, b.marks):
            return a
        return replace(a, marks=tuple(replace(m, xy=_lerp(m.xy, n.xy, u),
                                              angle=m.angle + u * (n.angle - m.angle))
                                      for m, n in zip(a.marks, b.marks)))
    if isinstance(a, Paths) and frames is not None:
        return replace(a, points=_heads(a.points, b.points, u, *frames))
    return a


def follows(a: Sequence[Mark], b: Sequence[Mark]) -> bool:
    """Whether each mark of `a` is the same mark on the next frame, `b`, so its points can be
    carried on a straight line: the same kind, size, words, team, glyph and event, the nearest of
    `b`'s by its centre, and its points in the order that lies nearest, no turn of a polygon's
    ring and no reversal of a line nearer. Marks that come in no fixed order, the Voronoi cells of
    dominant_regions, are held, not morphed from one player's cell into another's."""
    if len(a) != len(b) or not all(map(_alike, a, b)):
        return False
    centres = np.array([np.asarray(n.xy, float)[:, :2].mean(axis=0) for n in b]).reshape(-1, 2)
    for k, (m, n) in enumerate(zip(a, b)):
        p, q = np.asarray(m.xy, float)[:, :2], np.asarray(n.xy, float)[:, :2]
        if np.linalg.norm(centres - p.mean(axis=0), axis=1).argmin() != k:
            return False
        others = ([np.roll(q, s, axis=0) for s in range(1, len(q))] if m.kind == "polygon"
                  else [q[::-1]] if len(q) > 1 else [])
        here = np.linalg.norm(p - q, axis=1).max()
        if any(np.linalg.norm(p - o, axis=1).max() < here for o in others):
            return False
    return True


def _alike(m: Mark, n: Mark) -> bool:
    return (m.kind, np.shape(m.xy), m.text, m.team, m.glyph, m.number, m.event_id) == (
        n.kind, np.shape(n.xy), n.text, n.team, n.glyph, n.number, n.event_id)


def _framed(layers: Sequence[Layer]) -> None:
    """Refuse a map: it covers a span of the match, one picture, which a figure draws."""
    if any(isinstance(lay, Map) for lay in layers):
        raise ValueError("a map covers a span of the match: draw it with canvas.figure, never in "
                         "a video (trackviz.maps)")


def _heads(a: pd.DataFrame, b: pd.DataFrame, u: float, fa: int, fb: int) -> pd.DataFrame:
    """Each path of `a`, a player's or each of his own (`Paths.keys`), drawn at frame `fa`, with
    its head u of the way to where `b` has it at frame `fb`: its points before `fa`, the head,
    and, where `a` runs on past `fa`, `b`'s points from `fb`, the path's one strength u of the way
    from `a`'s to `b`'s. On one frame moved twice, `fa` equal to `fb`, the points shared are
    carried."""
    numbers = [c for c in ("x", "y", "z", "vx", "vy") if c in a and c in b]
    own = [k for k in ("player_id", "path") if k in a]
    if fa == fb:
        keys = [*(k for k in own if k in b), "frame_id"]
        q = b.drop_duplicates(keys).set_index(keys).reindex(pd.MultiIndex.from_frame(a[keys]))
        out = a.copy()
        for c in numbers:
            out[c] = _lerp(a[c], q[c], u)
        return out
    parts = []
    for _, g in a.groupby(own, sort=False):
        h = b[(b[own] == g[own].iloc[0]).all(axis=1)] if set(own) <= set(b) else b.iloc[:0]
        head, there = g[g["frame_id"] == fa], h[h["frame_id"] == fb]
        if head.empty or there.empty:
            parts.append(g)
            continue
        head = head.iloc[[0]].copy()
        for c in numbers:
            head[c] = _lerp(head[c], there[c].iloc[[0]].to_numpy(), u)
        # b's own point at fb lies ahead of the head: taken for a path with nothing ahead, it
        # would draw a faded stub in front of the token on the frames between, and on no other
        ahead = h[h["frame_id"] >= fb] if (g["frame_id"] > fa).any() else h.iloc[:0]
        path = pd.concat([g[g["frame_id"] < fa], head, ahead])
        if "strength" in g:
            s = g["strength"].iloc[0]
            path["strength"] = float(_lerp(s, there["strength"].iloc[0], u) if "strength" in there
                                     else s)
        parts.append(path)
    return pd.concat(parts, ignore_index=True) if parts else a


def slots(outs: Sequence[Output]) -> list[tuple]:
    """Each output's place in a layer's tuple, the same on two frames where the outputs match:
    its type, heading and style, and how many alike came before it."""
    seen: dict[tuple, int] = {}
    out = []
    for o in outs:
        k = (type(o).__name__, o.heading, o.style)
        seen[k] = seen.get(k, -1) + 1
        out.append((*k, seen[k]))
    return out


def _carried(a: tuple[Output, ...], b: tuple[Output, ...], u: float,
             frames: tuple[int, int]) -> tuple[Output, ...]:
    """A layer's outputs u of the way from frame a to frame b, each to its counterpart."""
    if not u:
        return a
    there = dict(zip(slots(b), b))
    return tuple(tween(o, there[k], u, frames) if k in there else o
                 for k, o in zip(slots(a), a))


def held(keys: Sequence[Key]) -> list[Key]:
    """The keys with each output's top held for the clip: a field's or a number's ring's that the
    layer sets frame by frame, or leaves to the frame's largest, becomes the largest of the clip,
    so a value keeps its colour or its width from one frame to the next."""
    tops: dict[tuple, float] = {}
    for key in keys:
        for i, outs in enumerate(key.outputs):
            for k, o in zip(slots(outs), outs):
                top = _top(o)
                if top is not None:
                    tops[i, k] = max(tops.get((i, k), top), top)

    def hold(i: int, outs: tuple[Output, ...]) -> tuple[Output, ...]:
        return tuple(replace(o, vmax=tops[i, k]) if (i, k) in tops and tops[i, k] > 0 else o
                     for k, o in zip(slots(outs), outs))

    return [replace(key, outputs=tuple(hold(i, outs) for i, outs in enumerate(key.outputs)))
            for key in keys]


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """(t, ...) values over t tracked frames smoothed in time for display: a centred
    Savitzky-Golay filter of order 2 over `window` frames, an odd number from 5, where every frame
    of the window has a value, and kept to the range the values span; elsewhere as they are."""
    from scipy.signal import savgol_filter
    v = np.asarray(values, float)
    _window(window)
    if len(v) < window or not np.isfinite(v).any():
        return v
    pad = [(window // 2,) * 2] + [(0, 0)] * (v.ndim - 1)
    whole = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.isfinite(v), pad, constant_values=False), window, axis=0).all(-1)
    s = savgol_filter(np.nan_to_num(v), window, 2, axis=0)
    return np.where(whole, np.clip(s, np.nanmin(v), np.nanmax(v)), v)


def _window(window: int) -> None:
    if window < 5 or window % 2 == 0:
        raise ValueError(f"a smoothing window is an odd number of frames, 5 or more, not "
                         f"{window}")


def _smoothed(keys: Sequence[Key], window: int) -> list[Key]:
    """The keys with each field's values, sizes and shade smoothed over them (`smooth`), where the
    field is on every key on the same cells; any other is left as it is."""
    outs = [[list(o) for o in k.outputs] for k in keys]
    for i in range(len(keys[0].outputs)):
        found: dict[tuple, int] = {}
        for k in keys:
            for s, o in zip(slots(k.outputs[i]), k.outputs[i]):
                if isinstance(o, Surface):
                    found[s] = found.get(s, 0) + 1
        for s in (s for s, n in found.items() if n == len(keys)):
            fields = [dict(zip(slots(k.outputs[i]), k.outputs[i]))[s] for k in keys]
            if not all(np.array_equal(f.x, fields[0].x) and np.array_equal(f.y, fields[0].y)
                       for f in fields):
                continue
            new = {n: smooth(np.stack([getattr(f, n) for f in fields]), window)
                   for n in ("values", "size", "shade")
                   if all(getattr(f, n) is not None for f in fields)}
            for t in range(len(keys)):
                j = slots(keys[t].outputs[i]).index(s)
                outs[t][i][j] = replace(fields[t], **{n: a[t] for n, a in new.items()})
    return [replace(k, outputs=tuple(map(tuple, o))) for k, o in zip(keys, outs)]


def _top(o: Output) -> float | None:
    """The top an output is drawn to on its frame where the layer sets it per frame or leaves it
    to the frame: a field's own, or a number's ring's largest; None for one that does not move."""
    if isinstance(o, Surface):
        return o.vmax
    if isinstance(o, PerPlayer):
        v = o.values
        if pd.api.types.is_bool_dtype(v.dtype) or not pd.api.types.is_numeric_dtype(v.dtype):
            return None
        return o.vmax if o.vmax is not None else float(np.nanmax(v.to_numpy(float), initial=0.0))
    return None


# ── the clips ─────────────────────────────────────────────────────────────────────────────────


def _factor(fps: int) -> int:
    if fps < FPS or fps % FPS:
        raise ValueError(f"a video plays at a whole multiple of the tracking's {FPS:g} frames a "
                         f"second, not {fps}")
    return int(fps // FPS)


def _ticks(ids: np.ndarray, factor: int) -> tuple[tuple[int, int, float], ...]:
    """The video's frames over tracked frames `ids`, each (i, j, u) on positions in `ids`:
    `factor` to a frame, u of the way to the next, a gap in the tracking held as long as it
    lasts, and the last frame once."""
    out: list[tuple[int, int, float]] = []
    for i in range(len(ids) - 1):
        gap = int(ids[i + 1] - ids[i])
        out += ([(i, i + 1, k / factor) for k in range(factor)] if gap == 1
                else [(i, i, 0.0)] * (factor * gap))
    return (*out, (len(ids) - 1, len(ids) - 1, 0.0))


def _cut(scene: Scene, first: int, last: int, span: tuple[int, int] | str | None) -> Scene:
    """The scene with only the players from `first` to `last` and the frames its timeline spans,
    the clip's or, for a strip over the half, the half's: what a figure of the clip reads, small
    enough to hand to each process."""
    f = scene.frames
    lo, hi = viz_timeline.span(scene, first, "half") if span == "half" else (first, last)
    return Scene(scene.match, f[(f.index >= lo) & (f.index <= hi)], scene.between(first, last),
                 scene.events, scene.marks, scene.phases)


def key(ctx: Context, layers: Sequence[Layer],
         notes: Mapping[str, Sequence[tuple[str, str]]] | None = None,
         preset: presets.Preset | None = None) -> Key:
    """A frame the models run on, the only place any runs: each layer's outputs on it, its events
    kept to those a `preset` selects, as `canvas.figure` runs them."""
    seen = presets.apply(ctx, preset) if preset else ctx
    return Key(ctx, tuple(run(lay, seen) for lay in layers),
               tuple(lay.absent(seen) if lay.recomputes else () for lay in layers), notes)


def _preset(figure: Mapping[str, object]) -> presets.Preset | None:
    p = figure.get("preset")
    return presets.get(p) if p is not None else None


def _figure(scene: Scene, keys: Sequence[Key], layers: Sequence[Layer], specs: Sequence[Spec],
            series: Sequence[Mapping[int, tuple[Output, ...]]], note: str,
            span: tuple[int, int] | str | None, kwargs: dict) -> dict:
    """The keywords every frame's figure takes: its title and its caption, `note` after the
    layers' credits, read off the first moved key where players move, else the first on which a
    layer draws something, so a clip that starts before its layer has anything is not titled by
    that, else the first; its timeline; the carrier's ring keyed throughout where any key has a
    carrier; and the size and legend place `canvas.figure` picks for the key whose tables run
    longest, so a table that grows along the clip fits on every frame."""
    import matplotlib.pyplot as plt
    kw = dict(kwargs)
    chosen = _preset(kw)
    ref = next((k for k in keys if k.context.moved), None) or next(
        (k for k in keys if any(map(draws, k.outputs))), keys[0])
    ctx = presets.apply(ref.context, chosen) if chosen else ref.context
    drawn = [lay for lay, outs in zip(layers, ref.outputs) if outs or not ctx.moved]
    kw["title"] = kw.get("title") or (drawn or layers)[0].title(ctx)
    credits = [lay.credit_on(ctx) for lay in drawn] + ([chosen.credit()] if chosen else [])
    caption = kw.get("caption") or " · ".join(dict.fromkeys(c for c in credits if c))
    kw["caption"] = " · ".join(c for c in (caption, note) if c)
    kw["timeline"] = span
    if kw.get("carrier", True) is True:
        kw["carrier"] = ("always" if any(events.carrier(k.context.events) is not None
                                         for k in keys) else True)
    if "size" not in kw or kw.get("legend", "auto") == "auto":
        # a band settled here that a later frame's keys overflow fails on that frame, asking for
        # the column: legend="side" takes any number of keys
        tallest = max(keys, key=_rows)
        c = _draw(scene, specs, series, kw, tallest, tallest, 0.0, figure_only=True)
        kw.setdefault("size", tuple(float(v) for v in c.fig.get_size_inches()))
        kw["legend"] = ({"down": "side", "across": "bottom"}[c.legend.flow] if c.legend
                        else False)
        plt.close(c.fig)
    return kw


def draws(outs: Sequence[Output]) -> bool:
    """Whether a layer's outputs on a frame draw anything: a field with a value, a value per
    player, per pair or per frame, a path's point or a mark."""
    for o in outs:
        if isinstance(o, Surface):
            drawn = np.nan_to_num(np.asarray(o.values, float)).any()
        elif isinstance(o, PerFrame):
            drawn = np.isfinite(o.value)
        elif isinstance(o, PerPlayer):
            drawn = not o.values.dropna().empty
        elif isinstance(o, PerPair):
            drawn = not o.pairs.empty
        else:
            drawn = len(o.points if isinstance(o, Paths) else o.marks) > 0
        if drawn:
            return True
    return False


def _rows(k: Key) -> int:
    """How many rows the tables of a key's outputs list, a value per player or per pair each."""
    return sum(len(o.values) if isinstance(o, PerPlayer) else len(o.pairs)
               for outs in k.outputs for o in outs
               if isinstance(o, (PerPlayer, PerPair)) and o.table)


def passage(scene: Scene, first: int, last: int, layers: Sequence[Layer], fps: int = FPS_OUT,
            smooth: int = 0, theme: Theme | None = None, dpi: int = DPI, note: bool = False,
            **figure: object) -> Clip:
    """A passage of `scene` from tracked frame `first` to tracked frame `last`, in one half,
    drawn with `layers` at `fps`: each layer run on each tracked frame of it, and nothing else.
    `smooth`, an odd number of tracked frames from 5, smooths each field over them (`smooth`),
    reading as many frames past the passage as the half has; 0, the default, draws each model as
    it gives it, since smoothed a field stands on a tracked frame where its model does not
    (docs/research/checks/video_flicker.py measures by how much). `theme` is drawn at `dpi`, DPI
    by default, 1080 pixels for a slide's 7.5 in; `note` adds to the caption that the frames
    between the tracked ones are interpolated; `figure` takes `canvas.figure`'s keywords, the same
    for every frame, a preset's included. A timeline, where a layer gives a value per frame or a
    preset is given, spans the passage, as it does for "window", unless `timeline` says otherwise.
    Ready for `frames` or `write`."""
    factor = _factor(fps)
    if smooth:
        _window(smooth)
    f = scene.frames
    if (first not in f.index or last not in f.index or last < first
            or f.loc[first, "period"] != f.loc[last, "period"]):
        raise ValueError(f"a passage runs from one tracked frame to a later one of the same half, "
                         f"not {first} to {last}")
    if not layers:
        raise ValueError("a video draws one layer or more")
    _framed(layers)
    half = np.sort(f.index[f["period"] == f.loc[first, "period"]].to_numpy())
    lo, hi = np.searchsorted(half, first), np.searchsorted(half, last)
    pad = smooth // 2
    read = half[max(lo - pad, 0):hi + pad + 1]
    keys = [key(scene.at(int(i)), layers, preset=_preset(figure)) for i in read]
    if smooth:
        keys = _smoothed(keys, smooth)
    ids = half[lo:hi + 1]
    keys = held(keys[lo - max(lo - pad, 0):][:len(ids)])
    timeline = figure.pop("timeline", "auto")
    curves = any(isinstance(o, PerFrame) for k in keys for outs in k.outputs for o in outs)
    if timeline == "auto":
        span = (first, last) if curves else "half" if figure.get("preset") is not None else None
    else:
        span = (first, last) if timeline == "window" else timeline
    return _clip(scene, keys, _ticks(ids, factor), layers, fps, first, last,
                 NOTES["passage"].format(fps=fps, source=FPS) if note and factor > 1 else "", span,
                 current(theme).but(dpi=dpi), figure)


def search(suggestion: Suggestion, layers: Sequence[Layer] | None = None,
           steps: str | Sequence[int] = "best", step_s: float = STEP_S, hold_s: float = HOLD_S,
           fps: int = FPS_OUT, theme: Theme | None = None, dpi: int = DPI, note: bool = False,
           **figure: object) -> Clip:
    """An annealing's search (`trackviz.annealing.Suggestion`) step by step on its frame: the
    frame it started from held `hold_s` seconds, each step of `steps` reached in `step_s`, the
    players on a straight line from one step to the next, and the last held `hold_s`. `steps` is
    "best", each step that found a new best, the last of them the suggestion; "accepted", each move
    the search took; or the step numbers of one's own. Each step is drawn as `Suggestion.figure`
    draws it, a moved frame under `layers`, the first objective's when None, with each objective
    on the frame as it was and at that step; `note` adds to the caption that the steps are joined
    on straight lines; `figure` takes `canvas.figure`'s keywords. So the legend keeps still, the
    moved players' keys stand from the first frame, before anyone moves, and their distances are
    left out unless `distances` asks."""
    s = suggestion
    if s.start.scene is None:
        raise ValueError("a search is drawn on a scene's frame: serve the frame from a "
                         "trackviz.scene.Scene")
    if isinstance(steps, str):
        if steps not in ("best", "accepted"):
            raise ValueError(f"steps is 'best', 'accepted' or step numbers, not {steps!r}")
        steps = s.steps.loc[s.steps[steps], "iteration"].tolist()
    picked = sorted({int(k) for k in steps})
    if not layers:
        own = s.objectives[0]
        layers = [own.layer()]
        if own.key:
            figure.setdefault("what", {layers[0].name: own.key})
    _framed(layers)
    figure.setdefault("distances", False)
    frames = [s.start, *(s.at(k) for k in picked)]
    words = ["At step 0", *(f"At step {k}" for k in picked)]
    keys = held([key(ctx, layers, s.notes(ctx, w), _preset(figure))
                  for ctx, w in zip(frames, words)])
    if any(k.context.moved for k in keys):
        figure.setdefault("origins", "always")
    hold, step = max(1, round(hold_s * fps)), max(1, round(step_s * fps))
    last = len(keys) - 1
    ticks = ((0, 0, 0.0),) * hold + tuple((i - 1, i, k / step) for i in range(1, last + 1)
                                           for k in range(step)) + ((last, last, 0.0),) * hold
    frame_id = int(s.start.frame["frame_id"])
    return _clip(s.start.scene, keys, ticks, layers, fps, frame_id, frame_id,
                 NOTES["search"] if note else "",
                 figure.pop("timeline", None), current(theme).but(dpi=dpi), figure)


def _clip(scene: Scene, keys: Sequence[Key], ticks: tuple, layers: Sequence[Layer], fps: int,
          first: int, last: int, note: str, span: tuple[int, int] | str | None, theme: Theme,
          figure: dict) -> Clip:
    """The clip from its keys and ticks, its figure's keywords settled on the whole scene, and
    each key's context cut loose from it, so a process is handed the clip's frames alone."""
    cut = _cut(scene, first, last, span)
    specs = tuple(Spec(lay.name, lay.provenance, lay.recomputes, lay.whole) for lay in layers)
    series = tuple({int(k.context.frame["frame_id"]): tuple(o for o in k.outputs[i]
                                                           if isinstance(o, PerFrame))
                    for k in keys if not k.context.moved} for i in range(len(layers)))
    kw = _figure(cut, keys, layers, specs, series, note, span, figure | {"theme": theme})
    keys = tuple(replace(k, context=replace(k.context, scene=None)) for k in keys)
    return Clip(cut, specs, keys, ticks, series, kw, fps)


# ── drawing ───────────────────────────────────────────────────────────────────────────────────


def pixels(c: canvas.Canvas) -> np.ndarray:
    """(h, w, 4) the figure's RGBA bytes as `Canvas.save` draws them, at the theme's dpi on its
    stage."""
    buf = io.BytesIO()
    with c.theme:
        c.fig.savefig(buf, format="rgba", dpi=c.theme.dpi, facecolor=c.theme.palette.stage,
                      bbox_inches=None)
    # Agg truncates a side times the dpi to whole pixels: a 16:9 slide at DPI is 1919 wide
    w, h = (int(v * c.theme.dpi) for v in c.fig.get_size_inches())
    return np.frombuffer(buf.getvalue(), np.uint8).reshape(h, w, 4)


def _draw(scene: Scene, specs: Sequence[Spec], series: Sequence[Mapping[int, tuple[Output, ...]]],
          figure: Mapping[str, object], a: Key, b: Key, u: float,
          figure_only: bool = False) -> np.ndarray | canvas.Canvas:
    """One frame of the video, u of the way from key `a` to key `b`, as pixels."""
    import matplotlib.pyplot as plt
    ctx = replace(a.context if not u else between(a.context, b.context, u), scene=scene)
    ids = (int(a.context.frame["frame_id"]), int(b.context.frame["frame_id"]))
    served = [_Served(spec, ctx.frame, _carried(oa, ob, u, ids), s, gone)
              for spec, oa, ob, s, gone in zip(specs, a.outputs, b.outputs, series, a.absent)]
    c = canvas.figure(scene, ctx, served, notes=a.notes, **figure)
    if figure_only:
        return c
    try:
        return pixels(c)
    finally:
        plt.close(c.fig)


def _chunk(scene: Scene, specs: Sequence[Spec], series: Sequence[Mapping[int, tuple]],
           figure: Mapping[str, object], keys: Mapping[int, Key],
           ticks: Sequence[tuple[int, int, float]]) -> list[np.ndarray]:
    return [_draw(scene, specs, series, figure, keys[i], keys[j], u) for i, j, u in ticks]


def workers(jobs: int, tasks: int) -> int:
    """How many processes draw: `jobs`, or with -1 as many as the cores and the memory available
    hold at WORKER_GIB each; never more than the tasks."""
    if jobs > 0:
        return max(1, min(jobs, tasks))
    cores = os.cpu_count() or 1
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
        cores = min(cores, int(free / 2 ** 20 / WORKER_GIB))
    except (OSError, StopIteration):
        pass
    return max(1, min(cores, tasks))


def frames(clip: Clip, jobs: int = 1) -> Iterator[np.ndarray]:
    """The video's frames in order, each (h, w, 4) RGBA bytes, drawn in `jobs` processes (-1:
    `workers`), each frame the same as drawn in one."""
    n = len(clip.ticks)
    parts = [clip.ticks[s:s + CHUNK] for s in range(0, n, CHUNK)]
    tasks = [(clip.scene, clip.layers, clip.series, clip.figure,
              {i: clip.keys[i] for t in part for i in t[:2]}, part) for part in parts]
    n_jobs = workers(jobs, len(tasks))
    if n_jobs == 1:
        for task in tasks:
            yield from _chunk(*task)
        return
    from joblib import Parallel, delayed, parallel_config
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for drawn in Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_chunk)(*task) for task in tasks):
            yield from drawn


def write(clip: Clip, path: str | Path, jobs: int = -1) -> Path:
    """The clip as an mp4 at `path`: its frames (`frames`, in `jobs` processes) through ffmpeg,
    libx264 at crf 18 in yuv420p, padded on the stage's colour to even dimensions."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("writing an mp4 needs ffmpeg on the PATH")
    out = Path(path)
    drawn = frames(clip, jobs)
    first = next(drawn)
    h, w = first.shape[:2]
    stage = clip.figure["theme"].palette.stage.lstrip("#")
    # yuv420p halves both sides for colour, so an odd side gains a column of the stage's colour
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{w}x{h}", "-r", str(clip.fps), "-i", "-",
           "-vf", f"pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=0x{stage}",
           "-c:v", CODEC, "-crf", str(CRF), "-pix_fmt", PIXELS, "-movflags", "+faststart",
           str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        proc.stdin.write(first.tobytes())
        for px in drawn:
            proc.stdin.write(px.tobytes())
        proc.stdin.close()
        code = proc.wait()
    except BaseException:
        # a frame that fails leaves no mp4 half written at `path`
        proc.kill()
        proc.communicate()
        out.unlink(missing_ok=True)
        raise
    if code:
        out.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg exited with {code} writing {out}")
    return out


# ── the command ───────────────────────────────────────────────────────────────────────────────


def _layer(spec: str) -> Layer:
    """A layer by name, with its keywords after a colon: "vision:player=PLAYER_ID,cells=5"."""
    import ast

    from .. import layers
    name, _, opts = spec.partition(":")
    kw = {k: ast.literal_eval(v) for k, v in (o.split("=", 1) for o in opts.split(",") if o)}
    return layers.get(name, **kw)


def main(argv: Sequence[str] | None = None) -> None:
    """The command: a passage's mp4, or a search's on one frame."""
    import argparse
    p = argparse.ArgumentParser(prog="python -m trackviz.viz.video", description=__doc__.split(
        "\n\n")[0])
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("passage", help="a passage of a match with any layers")
    a.add_argument("match")
    a.add_argument("first", type=int)
    a.add_argument("last", type=int)
    a.add_argument("layers", nargs="+", help="layer names, each with its keywords after a colon")
    s = sub.add_parser("search", help="an annealing's search on one frame, step by step")
    s.add_argument("match")
    s.add_argument("frame", type=int)
    s.add_argument("--objective", default="danger")
    s.add_argument("--steps", default="best")
    for q in (a, s):
        q.add_argument("--out", required=True)
        q.add_argument("--mode", default="dark", choices=("dark", "light"))
        q.add_argument("--fps", type=int, default=FPS_OUT)
        q.add_argument("--dpi", type=int, default=DPI)
        q.add_argument("--jobs", type=int, default=-1)
        q.add_argument("--note", action="store_true", help="say in the caption how the frames "
                       "between are drawn")
    args = p.parse_args(argv)
    scene = Scene.load(args.match)
    theme = Theme.preset(mode=args.mode)
    if args.what == "passage":
        clip = passage(scene, args.first, args.last, [_layer(n) for n in args.layers],
                       fps=args.fps, theme=theme, dpi=args.dpi, note=args.note)
    else:
        from .. import annealing
        clip = search(annealing.suggest(scene.at(args.frame), args.objective), steps=args.steps,
                      fps=args.fps, theme=theme, dpi=args.dpi, note=args.note)
    print(write(clip, args.out, args.jobs))


if __name__ == "__main__":
    main()
