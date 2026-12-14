"""Simulated annealing over moved players: databallpy's, extended through its own classes.

Given a frame, `suggest` looks for where the players of the team without the ball could have stood
to do better by an objective that recomputes on a moved frame. An annealing tries one small random
move of one player at a time; it keeps every move that improves the objective and, with a chance
that shrinks as its temperature cools, some that worsen it, so it can leave a poor arrangement
early and only climbs late. What comes out is a suggestion, drawn as not real (`trackviz.whatif`):
the other team stands still while it searches, and no criterion of this kind has been shown to
beat where players really stood.

It is databallpy 0.8.1's `optimize_tracking_frame`, run on its three classes extended here:

- `Objective`, an `ObjectiveTerm` that reads a frame as trackviz's layers do. Four ship, each
  scored for the team without the ball, higher the better: `ConcededDanger`, the dangerous
  accessible space the team on the ball reaches (`trackviz.accessible_space`), the default;
  `WeightedControl`, databallpy's own pitch control weighed by a threat, here the package's xG in
  place of its expected-threat grid, laid the way the team attacks in the period;
  `Pressure`, how soon an opponent reaches the player on the ball (`trackviz.pressure`); and
  `ConcededOBSO`, the off-ball scoring opportunity (`trackviz.obso`) on that xG.
- The limits, each a `Constraint`, as Groom et al. 2026 bound a step of their corner policy
  (section 2.1): `Displacement`, a player at most LIMIT_M along each axis from where he stood;
  and, when his velocity is searched too, `VelocityChange`, each component at most LIMIT_MS from
  his own, and `SpeedCap`, his speed at most his cap, the provider's `psv99` (`speed_caps`). By
  default only positions move and a player keeps the velocity he had, a speed he reached, so
  nothing is left to cap. A velocity here is the one a model reads, the causal one; the one a
  search finds is written as both of the frame's, the one drawn too (`trackviz.whatif.move`).
  databallpy's `TTIConstraint` is not among them: it asks where a player can be a second from
  now, and refuses a running player the spot he stands on.
- `Annealing`, a `SimulatedAnnealing` with four things changed, pinned in
  tests/test_annealing.py against the stock class: the frame it starts from is scored, where the
  stock best starts at 0 and an objective below 0 never beats it; a move is accepted against
  the frame it stands on, where the stock compares with the best found; the temperature starts
  on the scale of the objective's own changes on that frame, where the stock's 144 meets
  changes of thousandths; and every step is recorded, where the stock returns only the best
  frame. The stock's acceptance and its temperature stall a search together and neither does
  alone, so one case pins the two; on real frames a search ends higher with either put back
  (docs/research/checks/annealing.py). It cools as the stock does and keeps its patience. Its
  first proposals are scattered, every player at random inside his limits, and it steps on from
  the best of them: one player at a time, a search does not find a move that pays only when
  several make it together.

    s = suggest(scene.at(28163))                 # the dangerous space conceded, 2 m at the most
    s.values                                     # the objective on the frame given and with it
    s.figure().save("suggestion.png")            # the moved frame, dashed, with both values
    s.at(120)                                    # the frame as the search stood at step 120
    suggest(scene.at(28163), players=[player_id])   # that player alone
    apart(match_id, 28163)                       # each one, two and three of them, best first
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import combinations
from multiprocessing import get_context
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from databallpy.optimization.objectives import GRID_SIZE, WeightedPitchControlObjective
from databallpy.optimization.optimization import (
    Constraint,
    ObjectiveTerm,
    ObjectiveType,
    OptimizationResult,
    optimize_tracking_frame,
)
from databallpy.optimization.simulated_annealing import SimulatedAnnealing

from . import accessible_space, obso, pressure, whatif
from . import layers as registry
from . import xg as location_xg
from .io import Match
from .io.skillcorner import Root, read_aggregates
from .layers import Context, Layer
from .pitch_control import frame as databallpy_frame
from .scene import Scene

if TYPE_CHECKING:
    from .viz.canvas import Canvas

# Groom et al. 2026, section 2.1: a step is bounded to 2 m and to 2 m/s along each axis
LIMIT_M, LIMIT_MS = 2.0, 2.0
# The proposals of a search, the most one moves a player along each axis, in metres, and the
# share of them scattered first: tuned on frames of this data, where a search this long reaches
# most of what one ten times as long does (docs/research/checks/annealing.py, its report
# annealing.txt beside it). The velocity's step, in m/s, takes the position's by symmetry and is
# not tuned; the probes are set here.
ITERATIONS, STEP_M, SCATTER = 500, 1.0, 0.2
STEP_MS, PROBES = 1.0, 30
# the processes `apart` searches in: one reached 0.56 GiB (docs/research/checks/annealing.py)
JOBS = 12
VALUES = ("x", "y", "vx", "vy")
STEPS = ["iteration", "player_id", "team", *VALUES, "score", "accepted", "best", "temperature"]


def package_xg(root: Root = None) -> accessible_space.Value:
    """The package's location xG as an xG of a spot (`trackviz.xg`), its fit read once."""
    coef = location_xg.fit(root)
    return lambda x, y, goal: location_xg.value(x, y, goal, coef)


class Bridge:
    """One frame both ways: as databallpy reads it, and, from a row of it, as trackviz does.

    row      the frame as databallpy's functions take one (`trackviz.pitch_control.frame`)
    keys     each player's column id, `{team}_{player_id}`, in the frame's order
    """

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        p = ctx.players
        self.ids = p["player_id"].to_numpy()
        self.teams = p["team"].astype(str).to_numpy()
        self.keys = [f"{t}_{i}" for t, i in zip(self.teams, self.ids)]
        self.row = databallpy_frame(ctx)
        self.columns = [f"{k}_{v}" for k in self.keys for v in VALUES]
        self.was = self.row[self.columns].to_numpy(float).reshape(-1, 4)

    def values(self, row: pd.Series) -> np.ndarray:
        """(n, 4) each player's x, y, vx and vy in a databallpy frame, in the frame's order."""
        return row[self.columns].to_numpy(float).reshape(-1, 4)

    def moves(self, values: np.ndarray) -> dict[int, tuple[float, ...]]:
        """What `trackviz.whatif.move` takes to stand the players as `values` (n, 4) has them:
        each player who differs from the frame, at his position, and with his velocity where
        that differs too."""
        # a velocity the frame lacks is NaN in both, and NaN != NaN would flag every such player
        differs = (values != self.was) & ~(np.isnan(values) & np.isnan(self.was))
        return {int(self.ids[k]): tuple(float(v) for v in (
            values[k] if differs[k, 2:].any() else values[k, :2]))
            for k in np.flatnonzero(differs.any(axis=1))}

    def context(self, row: pd.Series) -> Context:
        """The frame with every player where a databallpy frame puts him, each one it moves
        flagged."""
        to = self.moves(self.values(row))
        return whatif.move(self.ctx, to) if to else self.ctx


class Game:
    """What databallpy's optimisation reads of its `Game`, from one frame of trackviz: the frame
    as a one-row table with the team on the ball, the pitch's size, and each team's column
    ids."""

    def __init__(self, bridge: Bridge, team: str) -> None:
        ctx = bridge.ctx
        self.tracking_data = pd.DataFrame([bridge.row.to_dict() | {"team_possession": team}],
                                          index=[int(ctx.frame["frame_id"])])
        self.pitch_dimensions = [ctx.match.pitch_length, ctx.match.pitch_width]
        self._ids = {t: [k for k, s in zip(bridge.keys, bridge.teams) if s == t]
                     for t in ("home", "away")}

    def get_column_ids(self, team: str | None = None) -> list[str]:
        return self._ids[team] if team else self._ids["home"] + self._ids["away"]


class Objective(ObjectiveTerm):
    """An objective of the annealing, read off a frame as trackviz's layers read one.

    `value` is the quantity itself on a frame, in its own unit, and `compute`, which databallpy
    maximises, that value for the team without the ball: `sign` is -1 for a quantity that team
    wants low. `words` and `fmt` are how a figure names and writes it, `layer` the layer that
    draws it and `key` that layer's words in the legend, its own name when empty.
    `defenders_only` marks one that reads only the moves of the team without the ball.

    ctx   the frame the search starts from
    team  "home" or "away" for the team on the ball; None reads the team in possession in the
          phase under way, and refuses a frame with the ball out of play
    """

    words: str
    fmt: str = ".2f"
    unit: str = ""
    key: str = ""
    sign: float = -1.0
    kind: ObjectiveType = ObjectiveType.GRID
    defenders_only: bool = False

    def __init__(self, ctx: Context, team: str | None = None) -> None:
        super().__init__(computation_type=self.kind)
        self.team = accessible_space.attacking(ctx, team)
        if self.team is None:
            raise ValueError("no team is on the ball at the frame: name the team, or take a "
                             "frame in play")
        self.bridge = Bridge(ctx)

    def value(self, ctx: Context) -> float:
        raise NotImplementedError

    def compute(self, input_frame: pd.Series) -> float:
        return self.sign * self.value(self.bridge.context(input_frame))

    def written(self, value: float) -> str:
        """A value as a figure writes it, with its unit."""
        return f"{value:{self.fmt}}{' ' + self.unit if self.unit else ''}"

    def layer(self) -> Layer:
        raise NotImplementedError


class ConcededDanger(Objective):
    """The dangerous accessible space the team on the ball reaches, in square metres
    (`trackviz.accessible_space.space`), which the team without it wants small.

    n_angles  the directions simulated round the ball, the library's own 30 for this measure
    xg        any xG of a spot to weigh the space by, in place of the package's
    """

    words, fmt, unit, key = "Dangerous space conceded", ".1f", "m²", "Dangerous space"

    def __init__(self, ctx: Context, team: str | None = None, n_angles: int = 30,
                 causal: bool = True, xg: accessible_space.Value | None = None) -> None:
        super().__init__(ctx, team)
        self.n_angles, self.causal, self.xg = n_angles, causal, xg
        # fitted once: left to `space`, every evaluation would read it from its cache again
        self.coef = None if xg is not None else location_xg.fit()

    def value(self, ctx: Context) -> float:
        return accessible_space.space(ctx, self.team, self.n_angles, self.causal, self.coef,
                                      self.xg).dangerous

    def layer(self) -> Layer:
        return registry.get("accessible_space", dangerous=True, team=self.team,
                            causal=self.causal, coef=self.coef, xg=self.xg)


class WeightedControl(Objective):
    """databallpy's `WeightedPitchControlObjective`: the threat of the cells the team without
    the ball controls, summed over the pitch, which that team wants large. The threat is an xG
    of each cell for the team on the ball, the package's unless one is given, in place of
    databallpy's expected-threat grid, and laid the way that team attacks in the period: the
    stock objective takes a grid for a home team and flips it for an away one, whichever way
    they play, so for the away team the grid is handed over flipped, and its flip lays it
    right. It holds the influence of the team on the ball as the frame has it, so it reads only
    the other team's moves.

    `threat` is the grid as the objective weighs it, (68, 106) over databallpy's own cells."""

    words, fmt, sign, defenders_only = "Threat the defending team controls", ".2f", 1.0, True

    def __init__(self, ctx: Context, team: str | None = None,
                 xg: accessible_space.Value | None = None) -> None:
        super().__init__(ctx, team)
        length, width = ctx.match.pitch_length, ctx.match.pitch_width
        gx, gy = np.meshgrid(np.linspace(-length / 2, length / 2, GRID_SIZE[0]),
                             np.linspace(-width / 2, width / 2, GRID_SIZE[1]))
        # the xG reads a spot as its team attacks +x: each cell is turned to that team's view
        d = accessible_space.direction(ctx, self.team)
        self.threat = np.asarray((xg or package_xg())(gx * d, gy * d, length / 2), float)
        game = Game(self.bridge, self.team)
        self.term = WeightedPitchControlObjective(
            game, game.tracking_data.iloc[0],
            xt_array=np.fliplr(self.threat) if self.team == "away" else self.threat)

    def value(self, ctx: Context) -> float:
        return self.compute(Bridge(ctx).row)

    def compute(self, input_frame: pd.Series) -> float:
        return float(self.term.compute(input_frame))

    def layer(self) -> Layer:
        return registry.get("pitch_control")


class Pressure(Objective):
    """How soon the fastest opponent reaches the player on the ball, in seconds
    (`trackviz.pressure.on_carrier`), which the team without it wants short. Refuses a frame
    with nobody on the ball."""

    words, fmt, unit, kind = "Time for an opponent to reach the ball", ".2f", "s", (
        ObjectiveType.PLAYER)

    def __init__(self, ctx: Context, team: str | None = None) -> None:
        super().__init__(ctx, team)
        if not np.isfinite(self.value(ctx)):
            raise ValueError("nobody is on the ball at the frame, or no opponent reaches him: "
                             "the pressure has no value to search on")

    def value(self, ctx: Context) -> float:
        return pressure.on_carrier(ctx)

    def layer(self) -> Layer:
        return registry.get("arrival_pressure")


class ConcededOBSO(Objective):
    """The chance the team on the ball scores with its next touch, summed over the pitch
    (`trackviz.obso.opportunity`), which the team without it wants small, on the package's xG
    unless one is given."""

    words, fmt, key = "Scoring chance conceded", ".2%", "OBSO"

    def __init__(self, ctx: Context, team: str | None = None,
                 xg: accessible_space.Value | None = None, causal: bool = True) -> None:
        super().__init__(ctx, team)
        self.causal, self.xg = causal, xg or package_xg()

    def value(self, ctx: Context) -> float:
        return float(obso.opportunity(ctx, self.xg, self.team, causal=self.causal).obso.sum())

    def layer(self) -> Layer:
        return registry.get("obso", xg=self.xg, team=self.team, causal=self.causal)


OBJECTIVES = {"danger": ConcededDanger, "control": WeightedControl, "pressure": Pressure,
              "obso": ConcededOBSO}


class Displacement(Constraint):
    """A player stands at most `limit` metres along each axis from where he stood in `frame`,
    the frame the search starts from, however many steps moved him."""

    def __init__(self, frame: pd.Series, limit: float = LIMIT_M) -> None:
        self.frame, self.limit = frame, limit

    def check(self, proposed_new_frame: pd.Series, player_id: str) -> bool:
        return all(abs(proposed_new_frame[f"{player_id}_{c}"] - self.frame[f"{player_id}_{c}"])
                   <= self.limit for c in ("x", "y"))


class VelocityChange(Constraint):
    """Each component of a player's velocity is at most `limit` m/s from the one he had in
    `frame`."""

    def __init__(self, frame: pd.Series, limit: float = LIMIT_MS) -> None:
        self.frame, self.limit = frame, limit

    def check(self, proposed_new_frame: pd.Series, player_id: str) -> bool:
        return all(abs(proposed_new_frame[f"{player_id}_{c}"] - self.frame[f"{player_id}_{c}"])
                   <= self.limit for c in ("vx", "vy"))


class SpeedCap(Constraint):
    """A player's speed is at most his cap, `caps` by column id in m/s, or the speed he had in
    `frame` where that was already over it; a player with no cap is not bound."""

    def __init__(self, frame: pd.Series, caps: Mapping[str, float]) -> None:
        self.caps = {k: max(float(cap), float(np.hypot(frame[f"{k}_vx"], frame[f"{k}_vy"])))
                     for k, cap in caps.items() if f"{k}_vx" in frame}

    def check(self, proposed_new_frame: pd.Series, player_id: str) -> bool:
        speed = np.hypot(proposed_new_frame[f"{player_id}_vx"],
                         proposed_new_frame[f"{player_id}_vy"])
        return bool(speed <= self.caps.get(player_id, np.inf))


@dataclass
class Recorded(OptimizationResult):
    """databallpy's result with what `Annealing` adds: `start`, the objective on the frame it
    started from, and `steps`, a row per proposal and player it moved, one for a step and one a
    player for a scattered proposal: where to, the proposal's score, whether it was accepted and
    whether it was the best so far, and the temperature after it; a proposal a constraint
    refused has no values and no score."""

    start: float
    steps: pd.DataFrame


class Annealing(SimulatedAnnealing):
    """databallpy's `SimulatedAnnealing` over one frame, with its start scored, its acceptance
    against the frame it stands on, its temperature on the objective's own scale, and every step
    recorded (the module's docstring says why each).

    The first `probes` proposals are taken only when they improve the objective, and the mean
    loss of those that worsen it sets the first temperature by databallpy's own formula,
    -loss / ln(p_0), so one of that size is then accepted with the chance p_0. The temperature
    cools by `cooling_rate` a proposal, databallpy's own when None. A proposal a constraint
    refuses is not scored. `velocity_perturbation`, in m/s, moves the player's velocity with his
    position.

    The first `scatter` proposals, before the probes, are not steps: each places every player
    the search may move at random within `scatter_m` of where he started along each axis, and
    the search goes on from the best of them, or from the start where none beats it. One player
    at a time, a search cannot make a move that pays only when several players make it together,
    a line stepping up as one; a scattered frame can land past it.
    """

    def __init__(self, game: Game, selected_frame_idx: int, objective_terms: list[ObjectiveTerm],
                 weights: list[float], constraints: list[Constraint] | None = None,
                 defending_players_to_optimize: list[str] | None = None,
                 distance_perturbation: float = STEP_M, num_iterations: int = ITERATIONS,
                 patience: int = 200, random_state: int | None = None, probes: int = PROBES,
                 cooling_rate: float | None = None, velocity_perturbation: float = 0.0,
                 scatter: int = 0, scatter_m: float = LIMIT_M) -> None:
        super().__init__(game=game, selected_frame_idx=selected_frame_idx,
                         objective_terms=objective_terms, weights=weights,
                         constraints=list(constraints or []),
                         defending_players_to_optimize=defending_players_to_optimize,
                         distance_perturbation=distance_perturbation,
                         num_iterations=num_iterations, patience=patience,
                         random_state=random_state, verbose=False)
        self.probes, self.velocity_perturbation = probes, velocity_perturbation
        self.scatter, self.scatter_m = scatter, scatter_m
        if cooling_rate is not None:
            self.cooling_rate = cooling_rate

    def scattered(self) -> pd.Series:
        """The starting frame with every player to move at random within `scatter_m` of where he
        stood along each axis; one a constraint refuses there stays where he stood."""
        proposed = deepcopy(self.frame)
        for player in self.defending_players_to_optimize:
            was = proposed[f"{player}_x"], proposed[f"{player}_y"]
            for c in ("x", "y"):
                proposed[f"{player}_{c}"] += self._rng.uniform(-self.scatter_m, self.scatter_m)
            if not all(c.check(proposed, player) for c in self.constraints):
                proposed[f"{player}_x"], proposed[f"{player}_y"] = was
        return proposed

    def perturbation(self, input_frame: pd.Series) -> pd.Series:
        """databallpy's move of one player's position, chosen at random, and with a velocity
        step his velocity too; the frame itself when a constraint refuses it."""
        proposed = super().perturbation(input_frame)
        if proposed is input_frame or not self.velocity_perturbation:
            return proposed
        (player,) = self.selected_players
        for c in ("vx", "vy"):
            proposed[f"{player}_{c}"] += self._rng.uniform(-self.velocity_perturbation,
                                                           self.velocity_perturbation)
        ok = all(c.check(proposed, player) for c in self.constraints)
        return proposed if ok else input_frame

    def run(self) -> Recorded:
        """The search: the scattered proposals, the probes, which only climb, and then the
        annealing, until the proposals run out or `patience` of them bring no new best."""
        current = deepcopy(self.frame)
        score = start = self.compute_objective(current)
        best, best_score, checkpoint = current, score, score
        losses: list[float] = []
        t, rows = 0.0, []
        for i in range(1, self.num_iterations + 1):
            scattered = i <= self.scatter
            proposal = self.scattered() if scattered else self.perturbation(current)
            moved = self.defending_players_to_optimize if scattered else self.selected_players
            if proposal is current:
                rows += [(i, player, *[np.nan] * 5, False, False, t) for player in moved]
            else:
                new = self.compute_objective(proposal)
                gain = new - score
                if i <= self.scatter + self.probes:
                    accepted = gain > 0
                    # a scattered proposal moves every player: its loss is not a step's, and
                    # would start the temperature on the wrong scale
                    if gain < 0 and not scattered:
                        losses.append(-gain)
                else:
                    if not t and losses:
                        t = -float(np.mean(losses)) / math.log(self.p_0)
                        losses = []
                    accepted = gain >= 0 or (t > 0 and math.exp(max(gain / t, -700.0))
                                             > self._rng.random())
                    t *= self.cooling_rate
                if accepted:
                    current, score = proposal, new
                improved = new > best_score
                if improved:
                    best, best_score = proposal, new
                rows += [(i, player, *(proposal[f"{player}_{v}"] for v in VALUES), new,
                          accepted, improved, t) for player in moved]
            if i % self.patience == 0:
                if checkpoint == best_score:
                    break
                checkpoint = best_score
        steps = pd.DataFrame(rows, columns=["iteration", "player", *VALUES, "score", "accepted",
                                            "best", "temperature"])
        return Recorded(best_frame=best, best_result=best_score, start=start, steps=steps)


def speed_caps(match: Match, root: Root = None) -> pd.Series:
    """Each of the match's players' speed cap in m/s, by player_id: his `psv99` in the season's
    physical aggregates, the 99th percentile of his speeds between 15 and 40 km/h, the highest of
    his rows, one per team and position group; and for a player with no row, the median of those
    of the players who have one. `psv99` lies below a player's true peak, so the cap errs on the
    safe side."""
    rows = read_aggregates("physical", ["player_id", "psv99"], root)
    caps = rows.groupby("player_id")["psv99"].max() / 3.6
    ids = match.roster["player_id"]
    return caps.reindex(ids).fillna(caps.median()).rename("cap_ms")


@dataclass(frozen=True, eq=False)
class Suggestion:
    """What an annealing found on one frame.

    start       the frame the search started from
    frame       the best frame found, the players it moved flagged (`trackviz.whatif.move`)
    objectives  the objectives searched on, and `weights` their weights
    values      a row per objective, by its words: its value on `start` and on `frame`, in its
                own unit, as `Objective.value` gives it
    steps       a row per proposal and player it moved: iteration, player_id, team, where to
                (x, y, vx, vy), the proposal's weighted score, whether it was accepted, whether
                it was the best so far, and the temperature after it; a proposal a limit refused
                has no values and no score
    """

    start: Context
    frame: Context
    objectives: tuple[Objective, ...]
    weights: tuple[float, ...]
    values: pd.DataFrame
    steps: pd.DataFrame

    def at(self, step: int) -> Context:
        """The frame as the search stood after `step` proposals: `start` with every move
        accepted up to it, each player at his latest."""
        taken = self.steps[(self.steps["iteration"] <= step) & self.steps["accepted"]]
        last = taken.groupby("player_id", sort=False)[list(VALUES)].last()
        bridge = self.objectives[0].bridge
        values = bridge.was.copy()
        at = {int(i): k for k, i in enumerate(bridge.ids)}
        for pid, row in zip(last.index, last.to_numpy(float)):
            values[at[int(pid)]] = row
        to = bridge.moves(values)
        return whatif.move(self.start, to) if to else self.start

    def notes(self, frame: Context | None = None, words: str = "With the suggestion"
              ) -> dict[str, list[tuple[str, str]]]:
        """Each objective on the frame the search started from and on `frame`, the suggestion
        when None, as the lines a figure sets in its legend (`trackviz.viz.canvas.figure`'s
        `notes`)."""
        out = {}
        for o, (_, row) in zip(self.objectives, self.values.iterrows()):
            now = row["suggestion"] if frame is None else o.value(frame)
            out[o.words] = [("Frame as it was", o.written(row["start"])),
                            (words, o.written(now))]
        return out

    def figure(self, layers: Sequence[Layer] | None = None, step: int | None = None,
               **kwargs: object) -> Canvas:
        """The suggestion as a figure (`trackviz.viz.canvas.figure`, whose keywords `kwargs`
        passes on): the moved frame, drawn as not real, under `layers`, the first objective's own
        when None, keyed in that objective's words for it, with each objective's value on the
        frame as it was and with the suggestion. `step` draws the search as it stood after that
        many proposals in its place."""
        from .viz import canvas
        if self.start.scene is None:
            raise ValueError("a figure is a scene's frame: serve the frame from a "
                             "trackviz.scene.Scene")
        frame = self.frame if step is None else self.at(step)
        notes = self.notes() if step is None else self.notes(frame, f"At step {step}")
        own = self.objectives[0]
        if not layers:
            layers = [own.layer()]
            if own.key:
                kwargs.setdefault("what", {layers[0].name: own.key})
        return canvas.figure(self.start.scene, frame, layers, notes=notes, **kwargs)


def suggest(ctx: Context, objective: str | Objective | Sequence[Objective] = "danger",
            weights: Sequence[float] | None = None, players: Collection[int] | None = None,
            velocity: bool = False, iterations: int = ITERATIONS, step_m: float = STEP_M,
            step_ms: float = STEP_MS, scatter: int | None = None, limit_m: float = LIMIT_M,
            limit_ms: float = LIMIT_MS, caps: Mapping[int, float] | None = None,
            constraints: Sequence[Constraint] = (), seed: int | None = 0, root: Root = None,
            **annealing: object) -> Suggestion:
    """Where the players of the team without the ball could have stood on `ctx` to do better by
    `objective`: one of OBJECTIVES by name, "danger" the default, an `Objective` built on the
    frame, or several with their `weights`, 1 each when None.

    players     the ids of the players the search may move; None, every player of the team
                without the ball
    velocity    search each moved player's velocity too, within `limit_ms` of his own along
                each axis and no faster than his cap; by default he keeps the one he had
    iterations  the proposals tried
    step_m      the most a step moves a player along each axis, and `step_ms` his velocity
    scatter     how many of the proposals, the first ones, place every player to move at random
                inside his limits, before the steps of one player each; None, SCATTER of them
    limit_m     the most a player ends from where he stood, along each axis
    caps        each player's speed cap in m/s, by player_id, `speed_caps` of the match when
                None; read only with `velocity`
    constraints further limits of one's own, databallpy `Constraint`s on the frame's columns
    seed        the random draws' seed, so a frame gives the same suggestion again; None draws
                anew each time
    annealing   further keywords of `Annealing`: `probes`, `cooling_rate`, `patience`

    The limits are measured from the frame given, a moved one included. An objective that reads
    only the team without the ball refuses a search that moves the other."""
    if isinstance(objective, str):
        if objective not in OBJECTIVES:
            raise KeyError(f"no objective {objective!r}: {', '.join(OBJECTIVES)}, or an "
                           "Objective of one's own")
        objective = OBJECTIVES[objective](ctx)
    terms = (objective,) if isinstance(objective, Objective) else tuple(objective)
    if not terms:
        raise ValueError("a search needs one objective or more")
    weighed = tuple(float(w) for w in (weights if weights is not None else [1.0] * len(terms)))
    team = terms[0].team
    bridge = terms[0].bridge
    game = Game(bridge, team)
    frame_id = int(ctx.frame["frame_id"])
    start = game.tracking_data.iloc[0]
    key = dict(zip((int(i) for i in bridge.ids), bridge.keys))
    if players is None:
        moving = game.get_column_ids("away" if team == "home" else "home")
    else:
        unknown = sorted(int(p) for p in set(players) - set(key))
        if unknown:
            raise KeyError(f"players {unknown} are not on frame {frame_id}")
        moving = [key[int(p)] for p in players]
    if any(o.defenders_only for o in terms) and any(k.startswith(team) for k in moving):
        raise ValueError("an objective here reads only the moves of the team without the ball: "
                         "leave the players of the team on it out")
    limits: list[Constraint] = [Displacement(start, limit_m)]
    if velocity:
        speeds = speed_caps(ctx.match, root) if caps is None else pd.Series(dict(caps))
        limits += [VelocityChange(start, limit_ms),
                   SpeedCap(start, {key[int(p)]: c for p, c in speeds.items() if int(p) in key})]
    found = optimize_tracking_frame(
        game, frame_id, list(terms), list(weighed), limits + list(constraints), Annealing,
        defending_players_to_optimize=moving, distance_perturbation=step_m,
        num_iterations=iterations, random_state=seed,
        velocity_perturbation=step_ms if velocity else 0.0, scatter_m=limit_m,
        scatter=round(SCATTER * iterations) if scatter is None else scatter, **annealing)
    best = bridge.context(found.best_frame)
    back = dict(zip(bridge.keys, zip((int(i) for i in bridge.ids), bridge.teams)))
    steps = found.steps.assign(player_id=[back[k][0] for k in found.steps["player"]],
                               team=[back[k][1] for k in found.steps["player"]])[STEPS]
    values = pd.DataFrame({"start": [o.value(ctx) for o in terms],
                           "suggestion": [o.value(best) for o in terms]},
                          index=pd.Index([o.words for o in terms], name="objective"))
    return Suggestion(ctx, best, terms, weighed, values, steps)


# ── some of them alone ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Apart:
    """A search that moved some players alone: who it might move, where it put those it did, by
    player_id in metres, its objectives' lines as `Suggestion.notes` words them, and its best
    score, -inf where it found nothing better than the frame as it was."""

    players: tuple[int, ...]
    to: dict[int, tuple[float, float]]
    notes: dict[str, list[tuple[str, str]]]
    score: float


def apart(match_id: int, frame: int, objective: str = "danger", upto: int = 3,
          jobs: int = JOBS, root: Root = None, **search: object) -> list[Apart]:
    """One search on a match's frame for each set of up to `upto` players of the team without the
    ball, so it can be said what moving one, two or three of them does, and which: the best first,
    231 of them for a whole team and sets of up to three. A set keeps the best of its own search
    and of those of the sets inside it, since any of its players may stay where he was and a
    search this short can miss that. `objective` is one of OBJECTIVES by name, `search` further
    keywords of `suggest`. They run in `jobs` processes, each holding the match's scene, and come
    out the same at any number."""
    ctx = Scene.load(match_id, root).at(frame)
    defending = ctx.players["team"] != OBJECTIVES[objective](ctx).team
    them = sorted(ctx.players.loc[defending, "player_id"].astype(int))
    sets = [c for k in range(1, upto + 1) for c in combinations(them, k)]
    one = partial(_apart, match_id, frame, objective, root, search)
    if jobs == 1:
        found = [one(c) for c in sets]
    else:
        with ProcessPoolExecutor(jobs, get_context("spawn")) as pool:
            found = list(pool.map(one, sets, chunksize=4))
    best: dict[tuple[int, ...], Apart] = {}
    for a in found:                          # the sets inside one come before it
        inside = [best[c] for c in combinations(a.players, len(a.players) - 1) if c]
        best[a.players] = replace(max([a, *inside], key=lambda b: b.score), players=a.players)
    return sorted(best.values(), key=lambda a: -a.score)


@lru_cache(1)
def _scene(match_id: int, root: Root) -> Scene:
    return Scene.load(match_id, root)


def _apart(match_id: int, frame: int, objective: str, root: Root, search: dict,
           players: tuple[int, ...]) -> Apart:
    s = suggest(_scene(match_id, root).at(frame), objective, players=players, root=root, **search)
    p = s.frame.players.set_index("player_id")
    to = {int(i): (float(p.at[i, "x"]), float(p.at[i, "y"])) for i in sorted(s.frame.moved)}
    score = s.steps.loc[s.steps["best"], "score"].max()
    return Apart(players, to, s.notes(words="Now"), -math.inf if pd.isna(score) else float(score))
