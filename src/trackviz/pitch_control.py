"""Pitch control: each team's control of every spot of the pitch, from where its players stand, how
they move and how far they are from the ball (Fernández & Bornn 2018, "Wide Open Spaces"), as
databallpy computes it.

The package calls databallpy 0.8.1's `get_pitch_control_single_frame` as it is. Three things in its
source differ from the paper, and tests/test_pitch_control.py pins each of them:

- it returns sigmoid(away - home), the away team's control, where its docstring says the home
  team's (pitch_control.py:282-284 and :318), so the layer reads it the right way round;
- it normalises each player's influence by its maximum over the grid (:216), where the paper's
  Eq. 13 divides by the density at the player's own position;
- its scale matrix leaves out the 1/2 of the paper's Eq. 19 (:88-93), so each player's influence
  spreads twice as far.

It is not a probability. On the passes of every match it ranks who got the ball well and forecasts
it worse than the base rate does, so the legend says control and no contour at 0.5 is drawn as who
gets the ball (docs/research/checks/pitch_control_passes.py). The grid runs from touchline to
touchline in cells of `cell_m` metres, both edges included, as databallpy lays it. Velocities are
the causal ones a model reads (`trackviz.kinematics`); databallpy leaves out a player who has none
(:240), so where the causal velocity is missing, in the first second of a stretch of tracking, the
centred one stands in for it.

    (out,) = layers.run(layers.get("pitch_control"), scene.at(28183))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .layers import Context, Layer, Surface, register

CELL_M = 1.0


@register
class PitchControl(Layer):
    """The home team's control of every spot of the pitch, as one two-team Surface.

    cell_m  the grid's spacing in metres
    causal  the velocities a model reads, which see only the past; False takes the centred ones
    """

    name = "pitch_control"
    citation = ("Fernández & Bornn 2018, Wide Open Spaces, as databallpy 0.8.1 computes it: each "
                "influence normalised by its maximum, its spread without the paper's 1/2")
    licence = "MIT"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_pitch_control.py::test_a_home_player_alone_by_a_spot_controls_it_for_home",
        "tests/test_pitch_control.py::"
        "test_databallpy_normalises_each_influence_by_its_maximum_over_the_grid",
        "tests/test_pitch_control.py::test_databallpy_leaves_out_the_papers_half_in_its_scale",
    )

    def __init__(self, cell_m: float = CELL_M, causal: bool = True) -> None:
        if cell_m <= 0:
            raise ValueError("cell_m is a length in metres, above 0")
        self.cell_m, self.causal = cell_m, causal

    def credit(self) -> str:
        return "Pitch control by databallpy"

    def title(self, ctx: Context) -> str:
        return "Space each team controls"

    def compute(self, ctx: Context) -> Surface:
        from databallpy.features.pitch_control import get_pitch_control_single_frame
        length, width = ctx.match.pitch_length, ctx.match.pitch_width
        nx, ny = (int(round(s / self.cell_m)) + 1 for s in (length, width))
        away = get_pitch_control_single_frame(frame(ctx, self.causal), [length, width],
                                              n_x_bins=nx, n_y_bins=ny)
        return Surface(x=np.linspace(-length / 2, length / 2, nx),
                       y=np.linspace(-width / 2, width / 2, ny), values=1.0 - away,
                       diverging=True, teams=("away", "home"), style="kit")


def frame(ctx: Context, causal: bool = True) -> pd.Series:
    """The context's frame as databallpy reads one: `{team}_{player_id}_x`, `_y`, `_vx` and `_vy`
    for every player, and the ball's `ball_x` and `ball_y`."""
    ball = ctx.frame.get("ball_x"), ctx.frame.get("ball_y")
    if any(pd.isna(b) for b in ball):
        raise ValueError("pitch control needs the ball's position at the frame")
    p = ctx.players
    vx, vy = velocities(p, causal)
    keys = [f"{team}_{pid}" for team, pid in zip(p["team"], p["player_id"])]
    values = np.c_[p["x"].to_numpy(float), p["y"].to_numpy(float), vx, vy]
    out = {f"{k}_{c}": v for k, row in zip(keys, values) for c, v in zip(("x", "y", "vx", "vy"),
                                                                          row)}
    return pd.Series(out | {"ball_x": float(ball[0]), "ball_y": float(ball[1])}, dtype=float)


def velocities(players: pd.DataFrame, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Each player's (vx, vy) in m/s: the causal ones, the centred one where the causal is
    missing, and the centred ones alone with `causal=False` or when the players carry no causal
    ones, as a frame built by hand may not."""
    if not {"vx", "vy"} <= set(players.columns):
        raise ValueError("a model needs the players' velocities, vx and vy, as the cache has them")
    centred = players[["vx", "vy"]].to_numpy(float)
    if not causal or not {"vx_causal", "vy_causal"} <= set(players.columns):
        return centred[:, 0], centred[:, 1]
    v = players[["vx_causal", "vy_causal"]].to_numpy(float)
    missing = np.isnan(v).any(axis=1)
    v[missing] = centred[missing]
    return v[:, 0], v[:, 1]
