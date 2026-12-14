"""Pressing Intensity: how likely each defender is to reach each attacker within a second and a
half, the measure of Bekkers (2025, "Pressing Intensity: An Intuitive Measure for Pressing in
Soccer", arXiv:2501.04712), drawn as a lane from each defender to each attacker he can press.

The numbers are unravelsports 1.2.1's own `time_to_intercept` and `probability_to_intercept`, called
with the roles the paper gives: the defender runs to where the attacker will be a second later,
after a reaction time, paying for the angle between his run and his velocity (Eq. 1-3), and a
logistic turns that time into a chance (Eq. 4). The library's `PressingIntensity` passes the team on
the ball as the pressers, so its matrix is the attackers' time to reach the defenders
(docs/research/checks/unravel_pressing_intensity.py), so the layer calls the two functions itself
with the defenders as the pressers (tests/test_pressing.py). The ball is a target too, merged
into the carrier, whose chance is the larger of his and the ball's, as the paper's Fig. 1 and the
library's `ball_method="max"` take it. A defender slower than `speed_threshold` presses no one, the
paper's active pressing (section 3.1, at 2 m/s in its Fig. 2). The other parameters are the paper's,
which the library takes as its defaults: 0.7 s to react, 12 m/s at most, sigma 0.45 s and T 1.5 s.

Velocities are the ones a model reads, causal, the centred where those are missing
(`trackviz.pitch_control.velocities`). The ball's is its step from the frame before over the clock
between them, the difference the library's dataset takes, and the ball is left out where that
frame has no ball or the step is faster than BALL_MAX_MS, the library's own cap. Positions are in 3D
as the library takes them, the players on the ground and the ball at its height. The team pressing
is the one out of possession in the phase under way, as the block reads it (`trackviz.block`).

The output is a PerPair of lanes, defender to attacker, for every pair whose chance reaches
`floor`, as wide and as solid as that chance; and a PerPlayer of the pressure on each attacker, one
minus the chance that no defender reaches him (Eq. 5), wherever it reaches `floor` too, its
figures in a table beside the pitch. Below the floor no defender reaches him that likely either,
so the rings and the lanes leave out the same attackers.

    out = layers.run(layers.get("pressing_intensity"), scene.at(28183))
"""
from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from . import events, refits
from .layers import Context, Layer, Output, PerPair, PerPlayer, register
from .pitch_control import velocities

REACTION_S, MAX_SPEED_MS, SIGMA_S, WITHIN_S = 0.7, 12.0, 0.45, 1.5
SPEED_MS = 2.0          # the paper's active pressing threshold (section 3.1, Fig. 2)
BALL_MAX_MS = 28.0      # unravelsports' max_ball_speed, above which a ball's step is a jump
# the shipped floor: the largest whose dropped pairs leave an attacker's pressure within 0.05 on
# 95% of the attacker-frames, so the lanes account for the rings; a refit on the matches present
# replaces it (docs/research/checks/lane_floors.py, `trackviz.refits.floor`)
FLOOR = 0.05
KEY = {"25%": 0.25, "50%": 0.5, "100%": 1.0}
BALL = ["ball_x", "ball_y", "ball_z"]


def sides(ctx: Context) -> tuple[str, str] | None:
    """The team on the ball and the team pressing, "home" or "away", in the phase under way; None
    while the ball is out of play."""
    if ctx.scene is None:
        raise ValueError("pressing reads the phase under way: serve the frame from a "
                         "trackviz.scene.Scene")
    team = ctx.scene.in_possession(int(ctx.frame["frame_id"]))
    if team is None:
        return None
    on = "home" if team == ctx.match.team_ids["home"] else "away"
    return on, "away" if on == "home" else "home"


def ball_velocity(ctx: Context) -> np.ndarray | None:
    """(3,) the ball's velocity in m/s, its step from the frame before over the clock between
    them; None where that frame carries no ball or the step is faster than BALL_MAX_MS."""
    t = int(ctx.frame["frame_id"])
    if ctx.scene is None or t - 1 not in ctx.scene.frames.index:
        return None
    frames = ctx.scene.frames
    before = frames.loc[t - 1]
    dt = float(ctx.frame["clock_s"]) - float(before["clock_s"])
    v = (ctx.frame[BALL].to_numpy(float) - before[BALL].to_numpy(float)) / dt if dt > 0 else None
    if v is None or not np.isfinite(v).all() or np.linalg.norm(v) > BALL_MAX_MS:
        return None
    return v


def chances(ctx: Context, causal: bool = True, ball: bool = True,
            speed_threshold: float | None = SPEED_MS, reaction_s: float = REACTION_S,
            max_speed: float = MAX_SPEED_MS, sigma: float = SIGMA_S,
            within_s: float = WITHIN_S) -> pd.DataFrame | None:
    """Each defender's chance of reaching each attacker within `within_s` seconds, defenders' ids
    by attackers' ids; None while the ball is out of play. With `ball`, the carrier's column takes
    the larger of his chance and the ball's."""
    from unravel.soccer.models.utils import probability_to_intercept, time_to_intercept
    s = sides(ctx)
    if s is None:
        return None
    on, pressing = s
    p = ctx.players
    vx, vy = velocities(p, causal)
    xyz = np.c_[p["x"].to_numpy(float), p["y"].to_numpy(float), np.zeros(len(p))]
    v = np.c_[vx, vy, np.zeros(len(p))]
    att, de = (p["team"] == on).to_numpy(), (p["team"] == pressing).to_numpy()
    ids = p["player_id"].to_numpy()
    targets, moving = xyz[att], v[att]
    carrier = events.carrier(ctx.events)
    vb = ball_velocity(ctx) if ball and carrier in set(ids[att]) else None
    if vb is not None:
        targets = np.vstack([targets, ctx.frame[BALL].to_numpy(float)])
        moving = np.vstack([moving, vb])
    # the paper's roles: the defenders press, so they go first, and the library hands back
    # targets by pressers
    chance = probability_to_intercept(
        time_to_intercept(xyz[de], targets, v[de], moving, reaction_s, max_speed).T,
        sigma, within_s)
    if vb is not None:
        k = int(np.flatnonzero(ids[att] == carrier)[0])
        chance[:, k] = np.fmax(chance[:, k], chance[:, -1])
        chance = chance[:, :-1]
    if speed_threshold:
        chance[np.hypot(vx, vy)[de] < speed_threshold] = 0.0
    return pd.DataFrame(chance, index=ids[de], columns=ids[att])


def pressure(chance: pd.DataFrame) -> pd.Series:
    """The pressure on each attacker, one minus the chance that no defender reaches him (Eq. 5),
    a missing chance counted as none."""
    return 1.0 - (1.0 - chance.fillna(0.0)).prod(axis=0)


@register
class PressingIntensity(Layer):
    """Who can press whom at the frame: a PerPair of lanes from each defender to each attacker he
    reaches within `within_s` with a chance of `floor` or more, and a PerPlayer of the pressure on
    each attacker under `floor` or more of it.

    floor            the smallest chance drawn as a lane, and the smallest pressure as a ring; None
                     for the refitted floor, or the shipped FLOOR where there is none
    total            the pressure on each attacker, a ring and a table beside the pitch
    targets          "all" the attackers, "carrier" the player on the ball alone, or a set of ids
    causal           the velocities a model reads; False takes the centred ones
    ball             the ball merged into the carrier, as the paper's Fig. 1 takes it
    speed_threshold  a defender slower than this, in m/s, presses no one; None for every defender
    """

    name = "pressing_intensity"
    citation = ("Bekkers 2025, Pressing Intensity: An Intuitive Measure for Pressing in Soccer "
                "(arXiv:2501.04712), computed by unravelsports 1.2.1 with the paper's roles")
    licence = "MPL-2.0"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_pressing.py::test_each_chance_is_eq_1_to_4_with_the_defender_pressing",
        "tests/test_pressing.py::test_unravelsports_own_model_has_the_attackers_pressing",
    )

    def __init__(self, floor: float | None = None, total: bool = True,
                 targets: str | Collection[int] = "all", causal: bool = True, ball: bool = True,
                 speed_threshold: float | None = SPEED_MS, within_s: float = WITHIN_S) -> None:
        if isinstance(targets, str) and targets not in ("all", "carrier"):
            raise ValueError(f"targets is 'all', 'carrier' or a set of ids, not {targets!r}")
        self.floor = refits.floor(self.name, FLOOR) if floor is None else floor
        self.total, self.causal, self.ball = total, causal, ball
        self.targets = targets if isinstance(targets, str) else frozenset(targets)
        self.speed_threshold, self.within_s = speed_threshold, within_s

    def credit(self) -> str:
        return "Pressing Intensity by unravelsports"

    def title(self, ctx: Context) -> str:
        if sides(ctx) is None:
            return "No pressing while the ball is out of play"
        return "Who can press whom"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        c = chances(ctx, self.causal, self.ball, self.speed_threshold, within_s=self.within_s)
        if c is None:
            empty = {k: pd.Series(dtype=float) for k in ("from_id", "to_id", "value")}
            return (PerPair(pairs=pd.DataFrame(empty), style="pressure"),)
        c = c[self._targets(ctx, c.columns)]
        pairs = (c.rename_axis(index="from_id", columns="to_id").stack().rename("value")
                 .reset_index())
        pairs = pairs[pairs["value"] >= self.floor].assign(strength=lambda d: d["value"])
        out: list[Output] = [PerPair(pairs=pairs.reset_index(drop=True), style="pressure",
                                     key=KEY, heading="Chance a defender reaches each attacker")]
        if self.total:
            total = pressure(c)
            total = total[total >= self.floor]
            cells = pd.DataFrame({"Pressure": total,
                                  "Pressers": (c[total.index] >= self.floor).sum(axis=0)
                                  .astype(float)})
            out.append(PerPlayer(values=total, cells=cells, style="pressure", key=KEY, vmax=1.0,
                                 table={"Pressure": ".0%", "Pressers": ".0f"},
                                 heading="Pressure on each attacker"))
        return tuple(out)

    def _targets(self, ctx: Context, attackers: pd.Index) -> list:
        """The attackers asked for, among those on the frame."""
        if self.targets == "all":
            return list(attackers)
        if self.targets == "carrier":
            carrier = events.carrier(ctx.events)
            return [a for a in attackers if a == carrier]
        return [a for a in attackers if a in self.targets]
