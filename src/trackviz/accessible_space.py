"""Accessible space, its danger and the defenders' cover shadows, and the completion of a pass in
any direction (Bischofberger & Baca 2026), as accessible-space 2.1.1 computes them.

The package hands the library one frame as its interface reads one: every player at the tracked
point with the velocity a model reads, the causal one and the centred where that is missing
(`trackviz.pitch_control.velocities`); the ball at its tracked point; the team the space is read
for, by default the one in possession in the phase under way; its player on the ball, the player
possession under way, whom the library keeps onside; the way that team attacks in the period,
from the match sheet; and each match's own pitch, so a simulated pass stops at that pitch's line.
Positions are never clipped.

`completion` is the expected completion (xC) of a pass from the ball towards each of some points:
get_expected_pass_completion with the library's published parameters, its fixed grid of pass
speeds and the pass cut at the pitch's line. `space` simulates a pass from the ball in each of
`n_angles` directions with the library's parameters for DAS (get_dangerous_accessible_space): the
field C(x) the attacking team can reach, the accessible space (AS) it covers in square metres, and
the dangerous accessible space (DAS), the field weighed by V(x), the location's value of
`trackviz.xg` or any xG of a spot its user gives (`Value`), where the library weighs it by its own
value with the goal at 52.5 m on every pitch (utility.py:112). `cover` is each defender's cover
shadow: the DAS the attackers gain when he leaves the pitch, as get_das_covered defines it, with
the same V(x). Under the offside rule, which the library applies, taking off the defender who
holds the line can leave attackers offside and lose the attack space, so a shadow can be below
zero.

`AccessibleSpace` draws the field as a Surface in the colour of what is safe, or with `dangerous`
the field weighed by V(x) in the colour of danger, at full strength at the 99th percentile of its
values above 0; `CoverShadow` rings each defender in the neutral ink, widening with his share of the
largest shadow, and offers both shadows, the dangerous and the total, in square metres for a table
beside the pitch (`trackviz.viz.per_player.panel`).

    s = space(scene.at(28183))
    s.accessible, s.dangerous           # square metres, and the same weighed by V(x)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import events, xg
from .layers import Context, Layer, PerPlayer, Surface, register
from .pitch_control import velocities

# xC's parameters: the library's published ones, which its own search refitted on these matches
# chose on every fold (docs/research/checks/accessible_space_passes.py)
XC: dict = {}
# directions simulated around the ball for a field: the library's DAS takes 30, 12 degrees apart,
# which at 30 m leaves rays 6 m apart; 120 draw the field as a field, at four times the cost
N_ANGLES, CELL_M = 120, 1.0
# set by eye: a field weighed by an xG at full strength at this percentile of its values above 0
TOP_PERCENTILE = 99
# the cover shadows as the table beside the pitch heads them
COVER_COLUMNS = {"dangerous": "Dangerous m²", "accessible": "Total m²"}
# an xG of a spot: f(x, y, goal) at spots in the attack's frame, towards +x, the pitch centred on 0
# and the attacked goal line at x = goal, which is half that match's pitch length
Value = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def attacking(ctx: Context, team: str | None = None) -> str | None:
    """The team the space is read for: the one asked for, or the one in possession in the phase
    under way; None while the ball is out of play."""
    if team is not None:
        if team not in ("home", "away"):
            raise ValueError(f"team is 'home', 'away' or None, not {team!r}")
        return team
    if ctx.scene is None:
        raise ValueError("accessible space reads the phase under way: serve the frame from a "
                         "trackviz.scene.Scene, or name the team")
    tid = ctx.scene.in_possession(int(ctx.frame["frame_id"]))
    return None if tid is None else ("home" if tid == ctx.match.team_ids["home"] else "away")


def direction(ctx: Context, team: str) -> float:
    """+1 when `team` attacks towards +x in the frame's period, -1 when towards -x."""
    home_right = ctx.match.play_direction[int(ctx.frame["period"]) - 1] == "left_to_right"
    return 1.0 if (team == "home") == home_right else -1.0


def box(ctx: Context) -> dict:
    """The match's own pitch as the library's keywords."""
    half_l, half_w = ctx.match.pitch_length / 2, ctx.match.pitch_width / 2
    return dict(x_pitch_min=-half_l, x_pitch_max=half_l, y_pitch_min=-half_w, y_pitch_max=half_w)


def frame(ctx: Context, team: str, causal: bool = True, passer: int | None = None) -> pd.DataFrame:
    """The context's frame as the library reads one: a row per player and one for the ball, with
    the team the space is read for, its player on the ball (`passer`, else the player possession
    under way) and the way that team attacks."""
    ball = ctx.frame.get("ball_x"), ctx.frame.get("ball_y")
    if any(pd.isna(b) for b in ball):
        raise ValueError("accessible space needs the ball's position at the frame")
    p = ctx.players
    vx, vy = velocities(p, causal)
    rows = pd.DataFrame({"player_id": p["player_id"].astype(object).to_numpy(),
                         "team": p["team"].astype(str).to_numpy(), "x": p["x"].to_numpy(float),
                         "y": p["y"].to_numpy(float), "vx": vx, "vy": vy})
    rows.loc[len(rows)] = ["ball", None, float(ball[0]), float(ball[1]), np.nan, np.nan]
    on_ball = events.carrier(ctx.events) if passer is None else passer
    return rows.assign(frame_id=int(ctx.frame["frame_id"]), period=int(ctx.frame["period"]),
                       team_in_possession=team,
                       player_in_possession=pd.Series([on_ball] * len(rows), dtype=object),
                       attacking_direction=direction(ctx, team))


def completion(ctx: Context, targets: np.ndarray, team: str | None = None,
               passer: int | None = None, causal: bool = True) -> np.ndarray:
    """The expected completion of a pass from the ball towards each of `targets` (n, 2), by the
    team asked for or in possession, `passer` (the player possession under way when None) left
    out of the race for it."""
    from accessible_space import get_expected_pass_completion
    side = attacking(ctx, team)
    if side is None:
        raise ValueError("no team is in possession at the frame: name the team")
    t = frame(ctx, side, causal, passer)
    who = t["player_in_possession"].iat[0]
    ball = t.loc[t["player_id"].eq("ball"), ["x", "y"]].to_numpy(float)[0]
    targets = np.atleast_2d(np.asarray(targets, float))
    passes = pd.DataFrame({"frame_id": t["frame_id"].iat[0], "player_id": who, "team": side,
                           "x0": ball[0], "y0": ball[1], "x1": targets[:, 0],
                           "y1": targets[:, 1]})
    xc = get_expected_pass_completion(
        passes, t, event_frame_col="frame_id", event_player_col="player_id",
        event_team_col="team", event_start_x_col="x0", event_start_y_col="y0",
        event_end_x_col="x1", event_end_y_col="y1", tracking_frame_col="frame_id",
        tracking_player_col="player_id", tracking_team_col="team", tracking_period_col="period",
        tracking_attacking_direction_col="attacking_direction", infer_attacking_direction=False,
        exclude_passer=who is not None and who in set(t["player_id"]), use_progress_bar=False,
        **box(ctx), **XC).xc
    return np.asarray(xc, float)


@dataclass(frozen=True, eq=False)
class Space:
    """One frame's passes simulated from the ball in every direction.

    sim         the library's SimulationResult, on its polar grid around the ball
    field       (PHI, T) C(x), what the attacking team can reach there, 0 off the pitch
    value       (PHI, T) V(x) on the same grid
    accessible  AS, the field over the pitch, in square metres
    dangerous   DAS, the field weighed by V(x) over the pitch
    """

    sim: object
    field: np.ndarray
    value: np.ndarray
    accessible: float
    dangerous: float


def _library_kw(n_angles: int) -> dict:
    return dict(frame_col="frame_id", player_col="player_id", ball_player_id="ball",
                team_col="team", period_col="period",
                attacking_direction_col="attacking_direction",
                team_in_possession_col="team_in_possession",
                player_in_possession_col="player_in_possession", infer_attacking_direction=False,
                use_progress_bar=False, n_angles=n_angles)


def _value(ctx: Context, team: str, value: Value | None,
           coef: np.ndarray | None) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """V(x) at the library's grid points, turned into `team`'s attack, the pitch centred on 0. The
    float32 grid turns in float64, as the library turns it (interface.py:994-995)."""
    d, goal = np.float64(direction(ctx, team)), ctx.match.pitch_length / 2
    if value is not None:
        return lambda x, y: value(x * d, y * d, goal)
    b = xg.fit() if coef is None else coef
    return lambda x, y: xg.value(x * d, y * d, goal, b)


def _areas(sim: object, v: np.ndarray, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    """AS and DAS of every simulated frame, as the library integrates them."""
    from accessible_space import as_dangerous_result, integrate_surfaces
    dangerous = as_dangerous_result(sim, v, danger_weight=1)
    return (integrate_surfaces(sim, **box(ctx)).attack_poss,
            integrate_surfaces(dangerous, **box(ctx)).attack_poss)


def space(ctx: Context, team: str | None = None, n_angles: int = N_ANGLES, causal: bool = True,
          coef: np.ndarray | None = None, value: Value | None = None) -> Space | None:
    """The frame's accessible space for the team asked for or in possession; None while the ball
    is out of play. `coef` are V(x)'s coefficients (`trackviz.xg.fit` when None); `value` replaces
    V(x) whole with any xG of a spot (`Value`)."""
    from accessible_space import clip_simulation_result_to_pitch, get_dangerous_accessible_space
    side = attacking(ctx, team)
    if side is None:
        return None
    ret = get_dangerous_accessible_space(frame(ctx, side, causal), **_library_kw(n_angles),
                                         **box(ctx))
    sim = ret.simulation_result
    v = _value(ctx, side, value, coef)(sim.x_grid, sim.y_grid)
    accessible, dangerous = _areas(sim, v, ctx)
    step = float(sim.r_grid[1] - sim.r_grid[0])
    field = clip_simulation_result_to_pitch(sim, **box(ctx)).attack_poss_density[0] * step
    return Space(sim, field, v[0], float(accessible[0]), float(dangerous[0]))


def covers(ctx: Context, team: str | None = None, n_angles: int = N_ANGLES, causal: bool = True,
           coef: np.ndarray | None = None, value: Value | None = None) -> pd.DataFrame:
    """Each defender's cover shadows, a row by player_id: the AS (`accessible`) and the DAS
    (`dangerous`) the team asked for or in possession gains when he leaves the pitch, in square
    metres; empty while the ball is out of play. One simulation per defender, all in one call,
    as get_das_covered runs them, which gives both."""
    from accessible_space import get_dangerous_accessible_space
    side = attacking(ctx, team)
    if side is None:
        return pd.DataFrame({"accessible": [], "dangerous": []},
                            index=pd.Index([], name="player_id"))
    t = frame(ctx, side, causal)
    defenders = t.loc[t["team"].ne(side) & t["player_id"].ne("ball"), "player_id"].tolist()
    every = pd.concat([t.assign(frame_id=0)] + [t[t["player_id"] != d].assign(frame_id=k + 1)
                                                for k, d in enumerate(defenders)],
                      ignore_index=True)
    ret = get_dangerous_accessible_space(every, **_library_kw(n_angles), **box(ctx))
    at = pd.Series(ret.frame_index.to_numpy(), index=every["frame_id"].to_numpy())
    at = at.groupby(level=0).first().astype(int)
    sim = ret.simulation_result
    areas = _areas(sim, _value(ctx, side, value, coef)(sim.x_grid, sim.y_grid), ctx)
    without = at.loc[1:].to_numpy()
    return pd.DataFrame({k: a[without] - a[at.loc[0]]
                         for k, a in zip(("accessible", "dangerous"), areas)},
                        index=pd.Index(defenders, name="player_id"))


def cover(ctx: Context, team: str | None = None, n_angles: int = N_ANGLES, causal: bool = True,
          dangerous: bool = True, coef: np.ndarray | None = None,
          value: Value | None = None) -> pd.Series:
    """Each defender's cover shadow, by player_id: the DAS, or with `dangerous` False the AS
    (`covers`)."""
    return covers(ctx, team, n_angles, causal, coef, value)["dangerous" if dangerous
                                                             else "accessible"]


def top(values: np.ndarray) -> float | None:
    """The value a field weighed by an xG is drawn at full strength at: TOP_PERCENTILE of its values
    above 0, None where none is."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.percentile(v, TOP_PERCENTILE)) if v.size else None


def grid(s: Space, ctx: Context, cell_m: float = CELL_M, dangerous: bool = False
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The field, or the field weighed by V(x), read off the polar grid onto cells of `cell_m`
    metres over the match's pitch, both edges included: linear between the two rays either side
    of a cell and between the two steps along them; 0 past the last step."""
    length, width = ctx.match.pitch_length, ctx.match.pitch_width
    x = np.linspace(-length / 2, length / 2, int(round(length / cell_m)) + 1)
    y = np.linspace(-width / 2, width / 2, int(round(width / cell_m)) + 1)
    f = s.field * (s.value if dangerous else 1.0)                       # (PHI, T)
    phi, r = np.asarray(s.sim.phi_grid)[0], np.asarray(s.sim.r_grid)
    bx = float(s.sim.x_grid[0, 0, 0] - r[0] * np.cos(phi[0]))
    by = float(s.sim.y_grid[0, 0, 0] - r[0] * np.sin(phi[0]))
    gx, gy = np.meshgrid(x, y)
    turn = (np.arctan2(gy - by, gx - bx) - phi[0]) % (2 * np.pi) / (2 * np.pi) * len(phi)
    i0 = np.floor(turn).astype(int) % len(phi)
    i1, wa = (i0 + 1) % len(phi), turn - np.floor(turn)
    along = (np.hypot(gx - bx, gy - by) - r[0]) / (r[1] - r[0])
    j0 = np.clip(np.floor(along).astype(int), 0, len(r) - 2)
    wr = np.clip(along - j0, 0.0, 1.0)

    def ray(i: np.ndarray) -> np.ndarray:
        return (1 - wr) * f[i, j0] + wr * f[i, j0 + 1]

    values = (1 - wa) * ray(i0) + wa * ray(i1)
    return x, y, np.where(along > len(r) - 1, 0.0, values)


@register
class AccessibleSpace(Layer):
    """The space the team on the ball can reach with a pass or a run, as one Surface: the field
    C(x) in the colour of what is safe ("space"), or with `dangerous` the field weighed by the
    location's value V(x) in the colour of danger ("dangerous_space"), drawn at full strength at
    its `top`.

    dangerous  weigh the field by V(x): dangerous accessible space
    team       "home" or "away" to read that team's space; None reads the team in possession in
               the phase under way, and draws nothing while the ball is out of play
    cell_m     the grid's spacing in metres
    n_angles   the directions simulated around the ball
    causal     the velocities a model reads; False takes the centred ones
    coef       V(x)'s coefficients (`trackviz.xg.fit`), fitted on the data present when None
    xg         any xG of a spot to weigh the field by (`Value`), in place of the package's
    """

    name = "accessible_space"
    citation = ("Bischofberger & Baca 2026, Dangerous Accessible Space, as accessible-space 2.1.1 "
                "computes it, its value field refitted on these matches with each pitch's goal")
    licence = "MIT"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_accessible_space.py::"
        "test_with_the_librarys_own_value_the_areas_are_the_librarys",
    )

    def __init__(self, dangerous: bool = False, team: str | None = None, cell_m: float = CELL_M,
                 n_angles: int = N_ANGLES, causal: bool = True,
                 coef: np.ndarray | None = None, xg: Value | None = None) -> None:
        if cell_m <= 0:
            raise ValueError("cell_m is a length in metres, above 0")
        if team not in (None, "home", "away"):
            raise ValueError(f"team is 'home', 'away' or None, not {team!r}")
        self.dangerous, self.team, self.cell_m = dangerous, team, cell_m
        self.n_angles, self.causal, self.coef, self.xg = n_angles, causal, coef, xg

    def credit(self) -> str:
        return ("Dangerous accessible" if self.dangerous else "Accessible") + (
            " space by accessible-space")

    def title(self, ctx: Context) -> str:
        if attacking(ctx, self.team) is None:
            return "No space within reach while the ball is out of play"
        return "Dangerous space within reach" if self.dangerous else "Space within reach"

    def compute(self, ctx: Context) -> Surface:
        role = "dangerous_space" if self.dangerous else "space"
        s = space(ctx, self.team, self.n_angles, self.causal, self.coef, self.xg)
        if s is None:
            length, width = ctx.match.pitch_length, ctx.match.pitch_width
            x = np.linspace(-length / 2, length / 2, int(round(length / self.cell_m)) + 1)
            y = np.linspace(-width / 2, width / 2, int(round(width / self.cell_m)) + 1)
            return Surface(x=x, y=y, values=np.zeros((len(y), len(x))), style=role)
        x, y, values = grid(s, ctx, self.cell_m, self.dangerous)
        return Surface(x=x, y=y, values=values, style=role,
                       vmax=top(values) if self.dangerous else None)


@register
class CoverShadow(Layer):
    """Each defender's cover shadow, the dangerous space the attackers gain without him, in
    square metres: a ring round him in the neutral ink, widening with his share of the largest on
    the frame and none at 0 or below, and both shadows, the dangerous and the total, offered for
    the table beside the pitch, the one ringed first (`trackviz.viz.per_player.panel`).

    dangerous  ring the DAS gained; False rings the AS
    team       "home" or "away" for the attacking team; None reads the team in possession in the
               phase under way, and writes nothing while the ball is out of play
    n_angles   the directions simulated around the ball
    causal     the velocities a model reads; False takes the centred ones
    coef       V(x)'s coefficients (`trackviz.xg.fit`), fitted on the data present when None
    xg         any xG of a spot to weigh the space by (`Value`), in place of the package's
    """

    name = "cover_shadow"
    citation = ("Bischofberger & Baca 2026, the DAS a defender covers, as accessible-space 2.1.1's "
                "get_das_covered defines it, its value field refitted on these matches")
    licence = "MIT"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_accessible_space.py::"
        "test_with_the_librarys_own_value_the_cover_shadows_are_get_das_covereds",
    )

    def __init__(self, dangerous: bool = True, team: str | None = None,
                 n_angles: int = N_ANGLES, causal: bool = True,
                 coef: np.ndarray | None = None, xg: Value | None = None) -> None:
        if team not in (None, "home", "away"):
            raise ValueError(f"team is 'home', 'away' or None, not {team!r}")
        self.dangerous, self.team, self.n_angles = dangerous, team, n_angles
        self.causal, self.coef, self.xg = causal, coef, xg

    def credit(self) -> str:
        return "Cover shadows by accessible-space"

    def title(self, ctx: Context) -> str:
        if attacking(ctx, self.team) is None:
            return "No cover shadows while the ball is out of play"
        return "Cover shadows on dangerous space" if self.dangerous else "Cover shadows"

    def compute(self, ctx: Context) -> PerPlayer:
        c = covers(ctx, self.team, self.n_angles, self.causal, self.coef, self.xg)
        order = ("dangerous", "accessible") if self.dangerous else ("accessible", "dangerous")
        cells = c[list(order)].rename(columns=COVER_COLUMNS)
        top = float(c[order[0]].max()) if len(c) else 0.0
        key = {f"{s:.1f} m²": s for s in (top / 4, top / 2, top)} if top > 0 else {}
        return PerPlayer(values=c[order[0]], cells=cells,
                         table={COVER_COLUMNS[k]: ".1f" for k in order}, style="cover", key=key)
