"""Off-ball scoring opportunity (Spearman 2018, "Beyond Expected Goals", MIT Sloan): the chance that
the team on the ball scores with its next on-ball event, spot by spot, as the product of three
fields over the pitch (its Eq. 2):

    OBSO(r) = S(r) · C(r) · T(r)

C is the team's control of r: the package's pitch control, databallpy's Fernández & Bornn
(`trackviz.pitch_control`), a declared variant of the paper's potential pitch control, with the
attackers in an offside position at the frame left out, as the paper zeroes their control rate
(`trackviz.offside.positions`, read live). T is where the next on-ball event happens (Eq. 6): a
normal distribution round the ball, `sigma` metres wide, weighed by C to the power `alpha` and
normalised to sum to 1 over the pitch. S is the chance a shot from r scores: an xG its user gives
(`trackviz.accessible_space.Value`), in place of the paper's chance per on-ball event by distance
to goal raised to β, a fudge factor the paper expects a better scoring model to replace (Eq. 7 and
its note 6). An xG is a shot's chance, so where no shot would follow the touch S reads high. σ and
α are the paper's estimates, 23.9 m and 1.04 (Table 1). Summed over the pitch, OBSO is the chance
of scoring with the next on-ball event.

The layer asks for its xG, so it draws wherever a provider or a user supplies one: without one it
draws nothing and its title says so. It is checked piece by piece against openstarlab-spaceeval's
`calc_obso`, of LaurieOnTracking's lineage, in docs/research/checks/obso_reference.py, which is
exploratory.

    p = opportunity(scene.at(28183), xg=value)
    p.obso.sum()                        # the chance of scoring with the next on-ball event
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import events
from .accessible_space import Value, attacking, direction, top
from .layers import Context, Layer, Surface, register
from .offside import positions
from .pitch_control import CELL_M, PitchControl

SIGMA_M, ALPHA = 23.9, 1.04         # Spearman 2018, Table 1: the transition's spread and weight


@dataclass(frozen=True, eq=False)
class Pieces:
    """One frame's OBSO and its three fields, each (ny, nx) over the pitch control's grid.

    x, y        cell centres in metres, touchline to touchline, both edges included
    control     C, the attacking team's control of each cell
    transition  T, where the next on-ball event happens, summing to 1
    score       S, the xG of a shot from each cell
    obso        S · C · T, summing to the chance of scoring with the next on-ball event
    """

    x: np.ndarray
    y: np.ndarray
    control: np.ndarray
    transition: np.ndarray
    score: np.ndarray
    obso: np.ndarray


def transition(x: np.ndarray, y: np.ndarray, ball: tuple[float, float], control: np.ndarray,
               sigma: float = SIGMA_M, alpha: float = ALPHA) -> np.ndarray:
    """T over the grid of cell centres `x` (nx,) and `y` (ny,) (Eq. 6): a normal distribution
    round `ball`, `sigma` metres wide, times `control` (ny, nx) to the power `alpha`, normalised
    to sum to 1; all 0 where the team controls nothing."""
    gx, gy = np.meshgrid(x, y)
    t = (np.exp(-((gx - ball[0]) ** 2 + (gy - ball[1]) ** 2) / (2 * sigma ** 2))
         * np.asarray(control, float) ** alpha)
    total = t.sum()
    return t / total if total > 0 else np.zeros_like(t)


def scoring(x: np.ndarray, y: np.ndarray, xg: Value, goal: float, sign: float) -> np.ndarray:
    """S over the grid: `xg` at each cell turned into the attack's frame, towards +x with the
    attacked goal line at x = `goal`; `sign` is +1 when the team attacks towards +x, and -1 turns
    the pitch half a turn, as dangerous space turns it."""
    gx, gy = np.meshgrid(x, y)
    return np.asarray(xg(gx * sign, gy * sign, goal), float)


def offside_ids(ctx: Context, team: str) -> set[int]:
    """The attackers of `team` in an offside position at the frame, read live: in the opponents'
    half and past both the ball and the second-last opponent, the player on the ball apart."""
    frames = pd.DataFrame({"frame_id": [int(ctx.frame["frame_id"])],
                           "ball_x": [float(ctx.frame["ball_x"])],
                           "ball_poss_team_id": [ctx.match.team_ids[team]],
                           "ball_poss_player_id": [events.carrier(ctx.events)]})
    p = positions(frames, ctx.players, ctx.match)
    return set(p.loc[p["offside"], "player_id"])


def control(ctx: Context, team: str, causal: bool = True, offside: bool = True,
            cell_m: float = CELL_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C over the pitch control's grid, (x, y, values): `team`'s control of each cell by
    databallpy's model, without its attackers in an offside position at the frame when
    `offside`."""
    if offside:
        out = offside_ids(ctx, team)
        ctx = replace(ctx, players=ctx.players[~ctx.players["player_id"].isin(out)])
    home = PitchControl(cell_m, causal).compute(ctx)
    return home.x, home.y, home.values if team == "home" else 1.0 - home.values


def opportunity(ctx: Context, xg: Value, team: str | None = None, sigma: float = SIGMA_M,
                alpha: float = ALPHA, offside: bool = True, cell_m: float = CELL_M,
                causal: bool = True) -> Pieces | None:
    """The frame's OBSO for the team asked for or in possession, with its three fields; None
    while the ball is out of play."""
    side = attacking(ctx, team)
    if side is None:
        return None
    x, y, c = control(ctx, side, causal, offside, cell_m)
    ball = (float(ctx.frame["ball_x"]), float(ctx.frame["ball_y"]))
    t = transition(x, y, ball, c, sigma, alpha)
    s = scoring(x, y, xg, ctx.match.pitch_length / 2, direction(ctx, side))
    return Pieces(x, y, c, t, s, s * c * t)


@register
class OBSO(Layer):
    """Where the team on the ball could score with its next on-ball event, as one Surface in the
    colour of danger ("obso"), drawn at full strength at its `top`
    (`trackviz.accessible_space.top`); nothing without an xG, and its title says so.

    xg       the xG of a spot (`trackviz.accessible_space.Value`), which the layer needs
    xg_name  the xG's name in the credit
    team     "home" or "away" for the attacking team; None reads the team in possession in the
             phase under way, and draws nothing while the ball is out of play
    sigma    the transition's spread round the ball, in metres
    alpha    the transition's weight on control
    offside  leave the attackers in an offside position out of the control, as the paper does
    cell_m   the grid's spacing in metres
    causal   the velocities a model reads; False takes the centred ones
    """

    name = "obso"
    citation = ("Spearman 2018, Beyond Expected Goals: control, transition and an xG given by its "
                "user, the control databallpy 0.8.1's Fernández & Bornn pitch control in place of "
                "the paper's potential pitch control")
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_obso.py::"
        "test_the_transition_is_a_normal_round_the_ball_weighed_by_control_summing_to_1",
        "tests/test_obso.py::test_on_a_real_frame_obso_is_its_three_fields_multiplied",
    )

    def __init__(self, xg: Value | None = None, xg_name: str = "the user's xG",
                 team: str | None = None, sigma: float = SIGMA_M, alpha: float = ALPHA,
                 offside: bool = True, cell_m: float = CELL_M, causal: bool = True) -> None:
        if team not in (None, "home", "away"):
            raise ValueError(f"team is 'home', 'away' or None, not {team!r}")
        if cell_m <= 0 or sigma <= 0:
            raise ValueError("cell_m and sigma are lengths in metres, above 0")
        self.xg, self.xg_name, self.team, self.sigma, self.alpha = xg, xg_name, team, sigma, alpha
        self.offside, self.cell_m, self.causal = offside, cell_m, causal

    def credit(self) -> str:
        return f"OBSO by trackviz, on databallpy's pitch control and {self.xg_name}"

    def title(self, ctx: Context) -> str:
        if self.xg is None:
            return "No scoring chances without an xG: give the layer one"
        if attacking(ctx, self.team) is None:
            return "No scoring chances while the ball is out of play"
        return "Scoring chances"

    def compute(self, ctx: Context) -> Surface:
        p = None if self.xg is None else opportunity(ctx, self.xg, self.team, self.sigma,
                                                     self.alpha, self.offside, self.cell_m,
                                                     self.causal)
        if p is None:
            length, width = ctx.match.pitch_length, ctx.match.pitch_width
            nx, ny = (int(round(s / self.cell_m)) + 1 for s in (length, width))
            return Surface(x=np.linspace(-length / 2, length / 2, nx),
                           y=np.linspace(-width / 2, width / 2, ny), values=np.zeros((ny, nx)),
                           style="obso")
        return Surface(x=p.x, y=p.y, values=p.obso, style="obso", vmax=top(p.obso))
