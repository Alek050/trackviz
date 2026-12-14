"""A pitch drawn upright, the goal a half attacks at the top, as a set piece is drawn: the frame and
each output turned a quarter about the centre spot for the drawing alone, so a model runs on the
frame as tracked and only what it draws turns.

A turn is 1, the goal at +x on top, -1, the goal at -x on top, or 0, the pitch lying as tracked. A
point (x, y) is drawn at (-turn * y, turn * x), so the team attacking the top goal has its left on
the left, as seen from behind it; the drawing keeps its handedness and nothing is mirrored. A word
stays upright, since only positions turn, and a label set along a line turns with the line.

    c = canvas.canvas(105, 68, "A corner", window="right")      # a half is upright: c.turn == 1
    players.draw_players(c.ax, turn.context(ctx, c.turn), colours)
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..layers import Context, Marks, Output, Paths, Surface

if TYPE_CHECKING:
    from .pitch import Box, Window

ROOM_ORDER = {1: (3, 0, 1, 2), -1: (1, 2, 3, 0)}   # which side's room each turned side takes


def sense(window: Window, vertical: bool | None = None) -> int:
    """The turn a figure is drawn at: a half upright, its goal on top, unless `vertical` is False;
    the whole pitch or a box of one's own lying unless `vertical` is True, and then upright with
    the right goal on top for the whole pitch, and for a box the goal of the half it sits in."""
    if vertical is False:
        return 0
    if window in ("left", "right"):
        return 1 if window == "right" else -1
    if not vertical:
        return 0
    return 1 if window is None or window[0] + window[1] >= 0 else -1


def point(x: np.ndarray, y: np.ndarray, turn: int) -> tuple[np.ndarray, np.ndarray]:
    """Where (x, y) in metres is drawn at `turn`."""
    return (-turn * np.asarray(y), turn * np.asarray(x)) if turn else (x, y)


def box(b: Box, turn: int) -> Box:
    """A box (x0, x1, y0, y1) in metres as drawn at `turn`."""
    if not turn:
        return b
    x0, x1, y0, y1 = b
    xs, ys = sorted((-turn * y0, -turn * y1)), sorted((turn * x0, turn * x1))
    return xs[0], xs[1], ys[0], ys[1]


def rooms(r: Box, turn: int) -> Box:
    """The room round the pitch's lines, (left, bottom, right, top) in metres, as drawn at
    `turn`: the side that comes to the left at a quarter anticlockwise is the top, and so on."""
    return r if not turn else tuple(r[i] for i in ROOM_ORDER[turn])


def angle(degrees: float, turn: int) -> float:
    """A label's angle at `turn`, in (-90, 90], so it turns with its line and never reads upside
    down."""
    a = degrees + 90.0 * turn
    while a > 90:
        a -= 180
    while a <= -90:
        a += 180
    return a


def context(ctx: Context, turn: int) -> Context:
    """The frame as the turned pitch draws it: each player's position and velocity and the ball's
    position turned, and the match with its length and width swapped, the pitch the drawing shows,
    which a renderer clips to. For drawing only: a model reads the frame as tracked."""
    if not turn:
        return ctx
    p = ctx.players.copy()
    p["x"], p["y"] = point(p["x"].to_numpy(float), p["y"].to_numpy(float), turn)
    if {"vx", "vy"} <= set(p.columns):
        p["vx"], p["vy"] = point(p["vx"].to_numpy(float), p["vy"].to_numpy(float), turn)
    f = ctx.frame.copy()
    if {"ball_x", "ball_y"} <= set(f.index):
        f["ball_x"], f["ball_y"] = (float(v) for v in point(f["ball_x"], f["ball_y"], turn))
    match = replace(ctx.match, pitch_length=ctx.match.pitch_width,
                    pitch_width=ctx.match.pitch_length)
    return replace(ctx, match=match, players=p, frame=f)


def output(o: Output, turn: int) -> Output:
    """An output as the turned pitch draws it: a field's cells and its grids, each mark's points
    and a label's angle, and each path's points and velocities. A value per player or per pair
    reads the players off the turned frame (`context`), and a value per frame is not on the
    pitch, so they are as they are."""
    if not turn:
        return o
    if isinstance(o, Surface):
        x, y = np.asarray(o.x, float), np.asarray(o.y, float)

        def grid(a: np.ndarray | None) -> np.ndarray | None:
            # (ny, nx) to the turned (nx, ny), each axis ascending as a field's grid is
            if a is None:
                return None
            a = np.asarray(a)
            return a[::-1].T if turn > 0 else a[:, ::-1].T
        nx, ny = (-y[::-1], x) if turn > 0 else (y, -x[::-1])
        return replace(o, x=nx, y=ny, values=grid(o.values), size=grid(o.size),
                       shade=grid(o.shade))
    if isinstance(o, Marks):
        turned = []
        for m in o.marks:
            xy = np.array(m.xy, float)
            xy[:, 0], xy[:, 1] = point(xy[:, 0].copy(), xy[:, 1].copy(), turn)
            turned.append(replace(m, xy=xy, angle=angle(m.angle, turn)))
        return replace(o, marks=tuple(turned))
    if isinstance(o, Paths):
        p = o.points.copy()
        p["x"], p["y"] = point(p["x"].to_numpy(float), p["y"].to_numpy(float), turn)
        if {"vx", "vy"} <= set(p.columns):
            p["vx"], p["vy"] = point(p["vx"].to_numpy(float), p["vy"].to_numpy(float), turn)
        return replace(o, points=p)
    return o
