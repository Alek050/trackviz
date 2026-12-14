"""A toy xRegain at the provider's counter-presses: the package outside trackviz that
tests/test_layers.py installs and draws through its entry point, the proof that anyone's model
draws with trackviz's output types with no line of trackviz changed. Its figure rebuilds
Performance Insights 26's "Why the counter-press failed" on the open data. It is a test case, not a
model of the package.

At a counter-press as SkillCorner marks one, an on-ball engagement of subtype counter_press, the
presser is ringed, and named if asked, and the new carrier wears the carrier's ring. The ghost
positions are the cells, `cell_m` apart, round the presser: each tile's area is the chance he
reaches its cell within Pressing Intensity's 1.5 s from where he stands, by that model's run
(Bekkers 2025, Eq. 1-4, `trackviz.pressing`), so a near alternative is a large tile and a far one
a small one; its colour is the toy xRegain there against where he stands, the pressure on the new
carrier, one minus the chance that no defender reaches him (Eq. 5), with the presser moved to the
cell at his own velocity and everyone else where they are: green where it would be higher, red
where it would be lower. The star is the cell he reaches more likely than not with the highest
pressure, the nearest to him among equals. The model is a toy: it draws the figure, it predicts no
regain.

    canvas.figure(scene, frame, [layers.get("xregain")], legend="side")   # once installed
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from unravel.soccer.models.utils import probability_to_intercept, time_to_intercept

from trackviz import pressing
from trackviz.layers import Context, Layer, Mark, Marks, Output, PerPlayer, Surface
from trackviz.pitch_control import velocities

# The cells' side, set by eye against the reference figure's squares; a cell he reaches more likely
# than not; how far the cells run either way, past any he reaches at FLOOR, below which a cell is
# not drawn
CELL_M, REACHABLE, SPAN_M = 2.0, 0.5, 30.0
FLOOR = pressing.FLOOR
KEY = {"Within reach, 25%": 0.25, "50%": 0.5, "100%": 1.0}


def engagement(ctx: Context) -> tuple[int, int] | None:
    """The presser and the new carrier of the counter-press under way at the frame, the earliest
    begun where two are; None where there is none or either player is off the frame."""
    ev = ctx.events
    if ev.empty or "event_subtype" not in ev:
        return None
    on = set(ctx.players["player_id"])
    cp = ev[(ev["event_type"] == "on_ball_engagement") & (ev["event_subtype"] == "counter_press")
            & ev["player_id"].isin(on) & ev["player_in_possession_id"].isin(on)]
    if cp.empty:
        return None
    first = cp.sort_values("frame_start", kind="stable").iloc[0]
    return int(first["player_id"]), int(first["player_in_possession_id"])


def ghosts(ctx: Context, presser: int, carrier: int, cell_m: float = CELL_M
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The cells round the presser, x (nx,) and y (ny,) in metres, the chance he reaches each
    within 1.5 s (ny, nx), and how far the pressure on the carrier moves with him there, NaN
    where he reaches it less likely than FLOOR or it is off the pitch; None while the ball is out
    of play."""
    now = pressing.chances(ctx)
    if now is None or carrier not in now.columns:
        return None
    base = float(pressing.pressure(now)[carrier])
    ids = ctx.players["player_id"].to_numpy()
    i = int(np.flatnonzero(ids == presser)[0])
    at = ctx.players[["x", "y"]].to_numpy(float)[i]
    vx, vy = velocities(ctx.players, True)
    steps = np.arange(-SPAN_M, SPAN_M + cell_m / 2, cell_m)
    x, y = at[0] + steps, at[1] + steps
    gx, gy = np.meshgrid(x, y)
    cells = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    t = time_to_intercept(np.r_[at, 0.0][None], cells, np.array([[vx[i], vy[i], 0.0]]),
                          np.zeros_like(cells), pressing.REACTION_S, pressing.MAX_SPEED_MS)
    reach = probability_to_intercept(t, pressing.SIGMA_S, pressing.WITHIN_S)[:, 0]
    inside = ((np.abs(cells[:, 0]) <= ctx.match.pitch_length / 2)
              & (np.abs(cells[:, 1]) <= ctx.match.pitch_width / 2))
    moved = ctx.players.astype({"x": float, "y": float})
    row = moved.index[i]
    delta = np.full(len(cells), np.nan)
    for k in np.flatnonzero((reach >= FLOOR) & inside):
        moved.loc[row, ["x", "y"]] = cells[k, :2]
        there = Context(ctx.match, ctx.frame, moved, ctx.events, frozenset({presser}), ctx.scene)
        delta[k] = float(pressing.pressure(pressing.chances(there))[carrier]) - base
    return x, y, reach.reshape(gx.shape), delta.reshape(gx.shape)


class CounterPress(Layer):
    """At a counter-press under way at the frame: a Surface of the ghost positions, drawn as
    tiles; a Marks of the ideal one, a star; and PerPlayers of the presser's ring and his name.

    cell_m  the ghost positions' spacing, in metres
    named   the presser's name by him; off by default, since his ring says who he is and a word
            set by him can cover the star
    """

    name = "xregain"
    citation = ("A toy xRegain: Pressing Intensity's pressure on the new carrier (Bekkers 2025, "
                "trackviz.pressing) at SkillCorner's counter-press engagements, its presser moved")
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = False

    def __init__(self, cell_m: float = CELL_M, named: bool = False) -> None:
        if not cell_m > 0:
            raise ValueError("cell_m is metres, above 0")
        self.cell_m, self.named = cell_m, named

    def credit(self) -> str:
        return "A toy xRegain by trackviz-xregain, on Pressing Intensity by unravelsports"

    def title(self, ctx: Context) -> str:
        if engagement(ctx) is None:
            return "No counter-press at this moment"
        return "Pressure on the carrier from where the presser could stand"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        found = engagement(ctx)
        grid = None if found is None else ghosts(ctx, *found, self.cell_m)
        if found is None or grid is None:
            return (Marks(marks=(), style="neutral"),)
        presser, _ = found
        x, y, reach, delta = grid
        drawn = np.isfinite(delta)
        field = Surface(x=x, y=y, values=0.5 + delta / 2, size=np.where(drawn, reach, np.nan),
                        diverging=True, style="danger|safe", ends=("Lower", "Higher"), key=KEY,
                        heading="Pressure from where the presser could stand")
        out: list[Output] = [field]
        near = drawn & (reach >= REACHABLE)
        if near.any():
            best = np.where(near, delta, -np.inf)
            top = np.flatnonzero(best.ravel() >= best.max() - 1e-9)
            gx, gy = np.meshgrid(x, y)
            p = ctx.players.set_index("player_id")
            d = np.hypot(gx.ravel()[top] - p.at[presser, "x"], gy.ravel()[top] - p.at[presser, "y"])
            k = top[int(np.argmin(d))]
            out.append(Marks(marks=(Mark("point", np.array([[gx.ravel()[k], gy.ravel()[k]]]),
                                         text="Most pressure within reach", glyph="star"),),
                             style="neutral", heading="Ideal ghost position"))
        out.append(PerPlayer(values=pd.Series({presser: True}), style="neutral",
                             heading="Presser evaluated"))
        if self.named:
            name = ctx.match.roster.set_index("player_id").at[presser, "short_name"]
            out.append(PerPlayer(values=pd.Series({presser: name}, dtype=object),
                                 style="neutral"))
        return tuple(out)
