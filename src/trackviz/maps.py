"""Event maps: many events of a match, a team or a player over a span of it in one figure, as Opta
Analyst's and SkillCorner's own graphics draw them.

A map is a layer whose figure covers a span of the match instead of one frame: the whole match,
the frame's half, the phase of play or the team possession under way at the frame, or a pair of
frames (`span=`). `trackviz.viz.canvas.figure` draws it with no players, no ball and no ring on the
carrier, the span in the score bug where a frame's clock stands, in the legend the count in a disc
of each output that counts events (`Output.count`) and the keys of the others, and the way the team
in focus attacks, and in the footer what the map counts (`Map.definition`). Each period is turned a
half where it has to be, so the team in focus attacks left to right on every map, as the references
draw it. A map draws alone or with other maps of its span, never beside a layer of one frame, and
the video and the 3D page leave maps out. Every map reads the provider's events and the tracking of
its span, so none is offered on a moved frame.

    figure(scene, 28183, [layers.get("move_map")])                  # the move under way
    figure(scene, 28183, [layers.get("run_map", player=PLAYER_ID)])
    figure(scene, 28183, [layers.get("press_map", team="away", span="half")])
"""
from __future__ import annotations

from collections.abc import Collection
from math import floor
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import pandas as pd

from .io import Match
from .io.skillcorner import FPS
from .layers import Context, Layer, Mark, Marks, Output, Paths, Surface, register
from .runs import WORDS as RUN_WORDS
from .style import TOKEN_M

if TYPE_CHECKING:
    from .scene import Scene

SPANS = ("match", "half", "phase", "possession")
Span = Literal["match", "half", "phase", "possession"] | tuple[int, int]
HALVES = {1: "First half", 2: "Second half"}
# the provider's four kinds of pressure on the player on the ball; its fifth, "other", is
# proximity and not pressure, as SkillCorner's "Game Intelligence: Out of Possession" words it
PRESSES = ("pressure", "pressing", "counter_press", "recovery_press")
# the widths, in metres, a press map's kernel is chosen among by leave-one-out likelihood, and the
# fewest presses it is drawn for: a width chosen on fewer rests on a handful (set by eye)
BANDWIDTHS_M, LEAST_PRESSES = np.arange(1.0, 15.01, 0.25), 10
SHOT_S = 3.0        # a shot followed on the tracking for at most this long, past any flight to goal
MAP_CELL_M = 1.0    # a density's cells
# a move ends in a goal where its team scores within this long of its last possession, the window
# of the provider's lead_to_goal (Dynamic Events specification, p. 44)
GOAL_S = 10.0


class Stretch(NamedTuple):
    """A map's span: its first and last frame, and its words in the score bug."""

    first: int
    last: int
    words: str


def stretch(scene: Scene, frame: int, span: Span) -> Stretch | None:
    """The span `span` at the tracked frame `frame`: the whole match, the frame's half, the phase of
    play or the team possession under way at it, or a pair of frames; None where none is under
    way, the ball out of play say."""
    f = scene.frames
    if span == "match":
        return Stretch(int(f.index.min()), int(f.index.max()), "Whole match")
    if span == "half":
        period = int(f.at[frame, "period"])
        ids = f.index[f["period"] == period]
        return Stretch(int(ids.min()), int(ids.max()), HALVES.get(period, f"Period {period}"))
    if span == "phase":
        rows = scene.phase_rows
        if frame >= len(rows) or rows[frame] < 0:
            return None
        row = scene.phases.iloc[rows[frame]]
        first, last = int(row["frame_start"]), int(row["frame_end"])
    elif span == "possession":
        pp = possessions(scene.events)
        under = pp[(pp["first_frame"] <= frame) & (frame <= pp["last_frame"])]
        if under.empty:
            return None
        first, last = int(under["first_frame"].iloc[-1]), int(under["last_frame"].iloc[-1])
    else:
        first, last = (int(v) for v in span)
    return Stretch(first, last, when(scene, first, last))


def possessions(events: pd.DataFrame) -> pd.DataFrame:
    """The player possessions in order of start, each with the team possession it belongs to as
    the provider marks them, `first_player_possession_in_team_possession` opening one, cut where
    a half starts, which the flag leaves open where a team ends a half on the ball, and that team
    possession's first and last frame: on every match each one is one team's and one possession
    flagged last closes it (tests/test_maps.py)."""
    pp = events[events["event_type"] == "player_possession"].sort_values(
        ["frame_start", "event_id"], kind="stable")
    period = pp["period"].to_numpy()
    opens = pp["first_player_possession_in_team_possession"].astype(bool).to_numpy()
    # the flag runs on through half-time where a team ends a half on the ball: a half opens one
    opens[1:] |= period[1:] != period[:-1]
    out = pp.assign(team_possession=np.cumsum(opens))
    group = out.groupby("team_possession")
    return out.assign(first_frame=group["frame_start"].transform("min"),
                      last_frame=group["frame_end"].transform("max"))


def when(scene: Scene, first: int, last: int) -> str:
    """A span's match clock, from its first tracked frame to its last, "1H 04:03–04:11", the half
    written once when both ends share it."""
    ids = scene.frames.index.to_numpy()
    a = ids[min(np.searchsorted(ids, first), len(ids) - 1)]
    b = ids[max(np.searchsorted(ids, last, "right") - 1, 0)]
    start, end = scene.clock(int(a)), scene.clock(int(b))
    return f"{start}–{end.split()[1]}" if start.split()[0] == end.split()[0] else f"{start}–{end}"


def sign(match: Match, side: str, period: object) -> np.ndarray:
    """+1 on each period where `side` attacks left to right, -1 where it attacks right to left: the
    half-turn of both coordinates that has it attack left to right."""
    p = np.asarray(period, int)
    home = np.asarray(match.play_direction)[p - 1] == "left_to_right"
    return np.where(home == (side == "home"), 1.0, -1.0)


def side_of(match: Match, team_id: object) -> str:
    """"home" or "away", by the team's id."""
    return "home" if team_id == match.team_ids["home"] else "away"


def team_name(match: Match, side: str) -> str:
    """A team's short name on the match sheet."""
    return match.sheet.get(f"{side}_team", {}).get("short_name", side)


def _scene(ctx: Context) -> Scene:
    if ctx.scene is None:
        raise ValueError("a map reads the match's events and tracking over a span: serve the "
                         "frame from a trackviz.scene.Scene")
    return ctx.scene


def _within(events: pd.DataFrame, kind: str, s: Stretch) -> pd.DataFrame:
    """The events of `kind` that start inside the span."""
    return events[(events["event_type"] == kind) & (events["frame_start"] >= s.first)
                  & (events["frame_start"] <= s.last)]


def _turned(rows: pd.DataFrame, columns: tuple[str, str], s: np.ndarray) -> np.ndarray:
    """(n, 2) the rows' x and y `columns`, each row turned by its sign `s`."""
    return rows[list(columns)].to_numpy(float) * s[:, None]


class Map(Layer):
    """A map of many events over a span of the match, drawn as the module says. A subclass
    computes its outputs over the span `stretch` gives at the context's frame, in the frame of the
    team in focus, `side`, attacking left to right, and defines in a sentence what it counts.

    span  "match", "half", "phase" or "possession" at the figure's frame, or a pair of frames
    team  the team in focus, "home" or "away", which attacks left to right in the map
    """

    licence, verdict, provenance, recomputes = "MIT", "PROVIDER", "provider model", False

    def __init__(self, span: Span = "match", team: str = "home") -> None:
        if not (span in SPANS or (isinstance(span, tuple) and len(span) == 2
                                  and int(span[0]) <= int(span[1]))):
            raise ValueError(f"span is one of {', '.join(SPANS)} or a pair of frames, first to "
                             f"last, not {span!r}")
        if team not in ("home", "away"):
            raise ValueError(f"team is 'home' or 'away', not {team!r}")
        self.span, self.team = span, team

    def stretch(self, ctx: Context) -> Stretch | None:
        """The span the map covers at the context's frame (`stretch`)."""
        return stretch(_scene(ctx), int(ctx.frame["frame_id"]), self.span)

    def side(self, ctx: Context) -> str:
        """The team in focus, which attacks left to right in the map."""
        return self.team

    def definition(self, ctx: Context) -> str:
        """What the map counts, in a sentence for the figure's footer; "" for none."""
        return ""


@register
class MoveMap(Map):
    """A team's move, from its first player possession to its last, the provider's team
    possession: each possession's first touch a disc holding its player's shirt number, his
    carry his tracked path, each pass an arrow to where the next possession began, a pass that
    ends the move to its target, and a shot an arrow along the ball's tracked flight. The move is
    the one an event of it belongs to, or the one under way at the frame.

    event    an event of the move, a possession or any event the provider ties to one
    numbers  each possession's first touch as a disc holding the player's shirt number
    carries  the carrier's tracked path where the provider marks the possession a carry
    """

    name = "move_map"
    citation = ("SkillCorner's team possessions, player possessions, passes, carries and shots "
                "(Dynamic Events specification, pp. 6, 39-43), placed on the tracking")
    pinned_by = (
        "tests/test_maps.py::test_a_move_is_the_provider_s_team_possession_numbered_and_linked",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, event: str | None = None, numbers: bool = True,
                 carries: bool = True) -> None:
        super().__init__("possession")
        self.event, self.numbers, self.carries = event, numbers, carries

    def credit(self) -> str:
        return "Possessions, passes and shots by SkillCorner"

    def definition(self, ctx: Context) -> str:
        return ("A move is SkillCorner's team possession, every player possession of one team "
                "from the first to the last")

    def title(self, ctx: Context) -> str:
        pp = self._move(ctx)
        if pp.empty:
            return "No move under way at this moment"
        scene, side = _scene(ctx), self.side(ctx)
        last = pp.iloc[-1]
        late = int(last["frame_end"]) + int(GOAL_S * FPS)
        scored = scene.score(late)[side] > scene.score(int(pp["frame_start"].iloc[0]))[side]
        end = (" to a goal" if scored and last["end_type"] == "shot"
               else " to a shot" if last["end_type"] == "shot" else "")
        return f"{team_name(ctx.match, side)}'s move{end}"

    def stretch(self, ctx: Context) -> Stretch | None:
        pp = self._move(ctx)
        if pp.empty:
            return None
        first, last = int(pp["frame_start"].iloc[0]), int(pp["frame_end"].iloc[-1])
        return Stretch(first, last, when(_scene(ctx), first, last))

    def side(self, ctx: Context) -> str:
        pp = self._move(ctx)
        return self.team if pp.empty else side_of(ctx.match, pp["team_id"].iloc[0])

    def _move(self, ctx: Context) -> pd.DataFrame:
        """The move's player possessions in order: the event's, or the one under way at the
        frame; none where none is."""
        pp = possessions(_scene(ctx).events)
        if self.event is not None:
            ev = _scene(ctx).events.set_index("event_id")
            if self.event not in ev.index:
                raise KeyError(f"{self.event!r} is not an event of match {ctx.match.match_id}")
            row = ev.loc[self.event]
            own = (self.event if row["event_type"] == "player_possession"
                   else row.get("associated_player_possession_event_id"))
            k = pp.loc[pp["event_id"] == own, "team_possession"]
        else:
            t = int(ctx.frame["frame_id"])
            k = pp.loc[(pp["first_frame"] <= t) & (t <= pp["last_frame"]), "team_possession"]
        return pp[pp["team_possession"].isin(k.tail(1))]

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        pp = self._move(ctx)
        if pp.empty:
            return (Marks(marks=(), style="move", heading="Pass"),)
        scene, side = _scene(ctx), self.side(ctx)
        s = sign(ctx.match, side, pp["period"])
        start, end = _turned(pp, ("x_start", "y_start"), s), _turned(pp, ("x_end", "y_end"), s)
        numbers = ctx.match.roster.set_index("player_id")["jersey_number"]
        out: list[Output] = []
        if self.carries:
            out.append(self._carries(scene, pp[pp["carry"].astype(bool)], ctx.match, side))
        passes, shots = [], []
        for i, row in enumerate(pp.itertuples()):
            if row.end_type == "pass":
                if i + 1 < len(pp):
                    to = start[i + 1]
                else:
                    reach = [(f"player_targeted_x_{k}", f"player_targeted_y_{k}")
                             for k in ("reception", "pass")]
                    filled = next((c for c in reach if pd.notna(getattr(row, c[0]))), None)
                    if filled is None:
                        continue
                    to = np.array([getattr(row, c) for c in filled], float) * s[i]
                # the head stops at the edge of the next possession's disc, or it hides under it
                stop = TOKEN_M / 2 if self.numbers and i + 1 < len(pp) else 0.0
                if np.isfinite([end[i], to]).all():
                    passes.append(Mark("arrow", _short(end[i], to, stop), text="Pass",
                                       team=side))
            elif row.end_type == "shot":
                flight = _flight(scene, int(row.frame_end), s[i])
                if flight is not None and np.isfinite(end[i]).all():
                    shots.append(Mark("arrow", np.array([end[i], flight]), text="Shot"))
        out.append(Marks(marks=tuple(passes), style="move", heading="Pass"))
        if shots:
            out.append(Marks(marks=tuple(shots), style="shots", heading="Shot"))
        if self.numbers:
            out.append(Marks(marks=tuple(
                Mark("point", start[i][None], glyph="disc", team=side, text="Shirt number",
                     number=str(int(numbers[p]))) for i, p in enumerate(pp["player_id"])
                if np.isfinite(start[i]).all()), style="kit", heading="Shirt number"))
        return tuple(out)

    @staticmethod
    def _carries(scene: Scene, pp: pd.DataFrame, match: Match, side: str) -> Paths:
        """Each carry's tracked path, from the carrier's first touch to his last, a path apart."""
        parts = []
        for row in pp.itertuples():
            p = scene.between(int(row.frame_start), int(row.frame_end))
            p = p.loc[p["player_id"] == row.player_id, ["player_id", "frame_id", "x", "y"]]
            k = sign(match, side, np.full(len(p), int(row.period)))
            parts.append(p.assign(x=p["x"] * k, y=p["y"] * k, path=row.event_id))
        points = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["player_id", "frame_id", "x", "y", "path"]).astype(
            {"player_id": int, "frame_id": int, "x": float, "y": float})
        return Paths(points=points, style="move", heading="Carry")


def _short(a: np.ndarray, b: np.ndarray, stop: float) -> np.ndarray:
    """(2, 2) the arrow from `a` to `b`, its head `stop` metres short of `b`, at the edge of the
    disc there; as it is where it is no longer than that."""
    d = np.hypot(*(b - a))
    return np.array([a, b - (b - a) * stop / d if d > stop else b])


def _flight(scene: Scene, frame: int, s: float) -> np.ndarray | None:
    """Where a shot struck at `frame` went, on the tracking, turned by `s` so it goes towards +x:
    the ball where it first crosses the goal line within SHOT_S, before the next player
    possession starts, or else where it got deepest towards that line, a save's or a goal's, since
    after a goal the tracked ball stays short of the line and then runs along it; None with no
    ball tracked."""
    ev = scene.events
    after = ev.loc[(ev["event_type"] == "player_possession") & (ev["frame_start"] > frame),
                   "frame_start"]
    stop = frame + int(SHOT_S * FPS)
    stop = min(stop, int(after.min())) if len(after) else stop
    f = scene.frames
    ball = f.loc[(f.index >= frame) & (f.index <= stop), ["ball_x", "ball_y"]].dropna()
    if ball.empty:
        return None
    xy = ball.to_numpy(float) * s
    out = np.flatnonzero(xy[:, 0] >= scene.match.pitch_length / 2)
    return xy[out[0] if len(out) else int(np.argmax(xy[:, 0]))]


@register
class RunMap(Map):
    """A player's or a team's off-ball runs over the span, each run its tracked path from its
    first frame to its last, a path apart, drawn as the runs are and counted in the legend; a run
    whose runner the tracking holds on none of its frames is neither.

    player    the runner, by id, whose team is then the team in focus; None for the team's
    subtypes  the provider's subtypes drawn, by its names (`trackviz.runs.WORDS`); None for all
    """

    name = "run_map"
    citation = ("SkillCorner's off-ball runs (Dynamic Events specification, pp. 6-7 and 24-25), "
                "drawn on the tracking")
    pinned_by = (
        "tests/test_maps.py::test_the_runs_map_draws_each_run_on_its_own_tracked_path",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, span: Span = "match", team: str = "home", player: int | None = None,
                 subtypes: Collection[str] | None = None) -> None:
        super().__init__(span, team)
        unknown = set(subtypes or ()) - set(RUN_WORDS)
        if unknown:
            raise ValueError(f"subtypes are named {', '.join(RUN_WORDS)}, not "
                             f"{', '.join(sorted(unknown))}")
        self.player = None if player is None else int(player)
        self.subtypes = None if subtypes is None else frozenset(subtypes)

    def credit(self) -> str:
        return "Off-ball runs by SkillCorner"

    def definition(self, ctx: Context) -> str:
        return ("An off-ball run is SkillCorner's: 0.7 s or more above 15 km/h without the ball, "
                "with a passing option during it or just after")

    def side(self, ctx: Context) -> str:
        if self.player is None:
            return self.team
        roster = ctx.match.roster.set_index("player_id")
        if self.player not in roster.index:
            raise KeyError(f"no player {self.player} in match {ctx.match.match_id}")
        return str(roster.at[self.player, "team"])

    def title(self, ctx: Context) -> str:
        who = (team_name(ctx.match, self.side(ctx)) if self.player is None
               else ctx.match.roster.set_index("player_id").at[self.player, "short_name"])
        return f"{who}'s off-ball runs" if len(self._runs(ctx)) else f"No off-ball runs by {who}"

    def _runs(self, ctx: Context) -> pd.DataFrame:
        s = self.stretch(ctx)
        if s is None:
            return _scene(ctx).events.iloc[:0]
        r = _within(_scene(ctx).events, "off_ball_run", s)
        r = (r[r["player_id"] == self.player] if self.player is not None
             else r[r["team_id"] == ctx.match.team_ids[self.side(ctx)]])
        return r if self.subtypes is None else r[r["event_subtype"].isin(self.subtypes)]

    def compute(self, ctx: Context) -> Paths:
        scene, side, parts = _scene(ctx), self.side(ctx), []
        runs = self._runs(ctx)
        for row in runs.itertuples():
            p = scene.between(int(row.frame_start), int(row.frame_end))
            p = p.loc[p["player_id"] == row.player_id, ["player_id", "frame_id", "x", "y"]]
            k = sign(ctx.match, side, np.full(len(p), int(row.period)))
            parts.append(p.assign(x=p["x"] * k, y=p["y"] * k, path=row.event_id))
        points = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["player_id", "frame_id", "x", "y", "path"]).astype(
            {"player_id": int, "frame_id": int, "x": float, "y": float})
        return Paths(points=points, style="runs", count=sum(not p.empty for p in parts),
                     heading="Off-ball runs")


@register
class LineBreakMap(Map):
    """The passes that broke a defensive line over the span, for the team in focus and against
    it: each an arrow from where it was struck to where it was received, or to its target where
    the provider has no reception, in its team's shirt, each team's counted in the legend.

    passes     "for", the team's own, "against", its opponent's, or "both"
    completed  only the passes the provider marks successful; False takes every one tried
    """

    name = "line_break_map"
    citation = ("SkillCorner's line breaks of each pass (Dynamic Events specification, pp. 15-17, "
                "70-74), on its player possessions")
    pinned_by = (
        "tests/test_maps.py::test_line_breaking_passes_are_the_provider_s_for_and_against",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, span: Span = "match", team: str = "home", passes: str = "both",
                 completed: bool = True) -> None:
        super().__init__(span, team)
        if passes not in ("for", "against", "both"):
            raise ValueError(f"passes is 'for', 'against' or 'both', not {passes!r}")
        self.passes, self.completed = passes, completed

    def credit(self) -> str:
        return "Line breaks by SkillCorner"

    def definition(self, ctx: Context) -> str:
        what = "completed pass" if self.completed else "pass"
        return (f"A line-breaking pass is a {what} SkillCorner marks as going through or around "
                "the first, the second-last or the last line of an organised defence")

    def title(self, ctx: Context) -> str:
        words = {"for": "by", "against": "against", "both": "for and against"}[self.passes]
        return f"Line-breaking passes {words} {team_name(ctx.match, self.team)}"

    def compute(self, ctx: Context) -> tuple[Marks, ...]:
        s, other = self.stretch(ctx), "away" if self.team == "home" else "home"
        sides = {"for": [self.team], "against": [other], "both": [self.team, other]}[self.passes]
        pp = (_within(_scene(ctx).events, "player_possession", s) if s is not None
              else _scene(ctx).events.iloc[:0])
        pp = pp[(pp["end_type"] == "pass") & pp["furthest_line_break"].notna()]
        if self.completed:
            pp = pp[pp["pass_outcome"] == "successful"]
        out = []
        for side in sides:
            own = pp[pp["team_id"] == ctx.match.team_ids[side]]
            k = sign(ctx.match, self.team, own["period"])
            to = _turned(own, ("player_targeted_x_reception", "player_targeted_y_reception"), k)
            at = _turned(own, ("player_targeted_x_pass", "player_targeted_y_pass"), k)
            to = np.where(np.isnan(to), at, to)
            fro = _turned(own, ("x_end", "y_end"), k)
            arrows = tuple(Mark("arrow", np.array([a, b]), team=side)
                           for a, b in zip(fro, to) if np.isfinite([a, b]).all())
            out.append(Marks(marks=arrows, style="kit", count=len(arrows),
                             heading=team_name(ctx.match, side)))
        return tuple(out)


@register
class PressMap(Map):
    """Where a team pressed the player on the ball over the span: each press where its defender
    engaged, the provider's on-ball engagement's own spot, as a density, a Gaussian kernel as wide
    as best predicts each press from the others (`bandwidth`), counted in the legend; LEAST_PRESSES
    at the least, or no density and the title says so.

    subtypes  the provider's kinds of engagement counted, by its names; the four that are pressure
              (PRESSES) by default, "other" being proximity
    """

    name = "press_map"
    citation = ("SkillCorner's on-ball engagements (Dynamic Events specification, pp. 8, 20-22), "
                "as a kernel density whose width leave-one-out likelihood chooses")
    pinned_by = (
        "tests/test_maps.py::test_the_press_density_is_the_team_s_presses_smoothed_as_they_predict",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )
    KINDS = (*PRESSES, "other")

    def __init__(self, span: Span = "match", team: str = "home",
                 subtypes: Collection[str] = PRESSES) -> None:
        super().__init__(span, team)
        unknown = set(subtypes) - set(self.KINDS)
        if unknown or not subtypes:
            raise ValueError(f"subtypes are some of {', '.join(self.KINDS)}, not "
                             f"{', '.join(sorted(unknown)) or 'none'}")
        self.subtypes = frozenset(subtypes)

    def credit(self) -> str:
        return "On-ball engagements by SkillCorner"

    def definition(self, ctx: Context) -> str:
        xy = self._presses(ctx)
        said = "Each press is where a defender engaged the player on the ball"
        if len(xy) < LEAST_PRESSES:
            return said
        return (f"{said}, spread over {bandwidth(xy):g} m, the width that best predicts each "
                "press from the others")

    def title(self, ctx: Context) -> str:
        n = len(self._presses(ctx))
        team = team_name(ctx.match, self.team)
        if n < LEAST_PRESSES:
            return f"{n} presses by {team}, too few to map"
        return f"Where {team} pressed"

    def _presses(self, ctx: Context) -> np.ndarray:
        s = self.stretch(ctx)
        if s is None:
            return np.empty((0, 2))
        e = _within(_scene(ctx).events, "on_ball_engagement", s)
        e = e[(e["team_id"] == ctx.match.team_ids[self.team])
              & e["event_subtype"].isin(self.subtypes)].dropna(subset=["x_start", "y_start"])
        return _turned(e, ("x_start", "y_start"), sign(ctx.match, self.team, e["period"]))

    def compute(self, ctx: Context) -> Output:
        xy = self._presses(ctx)
        if len(xy) < LEAST_PRESSES:
            return Marks(marks=(), style="pressure", count=len(xy), heading="Presses")
        half = np.array([ctx.match.pitch_length, ctx.match.pitch_width]) / 2
        x, y = (np.arange(-h + MAP_CELL_M / 2, h, MAP_CELL_M) for h in half)
        field = density(xy, bandwidth(xy), x, y)
        return Surface(x=x, y=y, values=field / field.max(), style="pressure", count=len(xy),
                       ends=("Fewer", "More"), heading="Presses")


def bandwidth(xy: np.ndarray) -> float:
    """The width in metres of the isotropic Gaussian kernel that best predicts each point of `xy`
    (n, 2) from the others, by leave-one-out likelihood over BANDWIDTHS_M: the data's own choice,
    where Scott's and Silverman's rules assume one Gaussian and smooth several foci into one."""
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    best, top = BANDWIDTHS_M[0], -np.inf
    for h in BANDWIDTHS_M:
        k = np.exp(-d2 / (2 * h * h))
        # leave one out: a point never predicts itself, or the narrowest width would always win
        np.fill_diagonal(k, 0.0)
        like = np.log(k.sum(1) / ((len(xy) - 1) * 2 * np.pi * h * h) + 1e-300).sum()
        if like > top:
            best, top = float(h), like
    return best


def density(xy: np.ndarray, h: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(len(y), len(x)) the Gaussian kernel density of the points `xy` at width `h` on the cell
    centres `x` by `y`, in points per square metre."""
    gx, gy = np.meshgrid(x, y)
    d2 = (gx.ravel()[:, None] - xy[:, 0]) ** 2 + (gy.ravel()[:, None] - xy[:, 1]) ** 2
    return (np.exp(-d2 / (2 * h * h)).sum(1) / (len(xy) * 2 * np.pi * h * h)).reshape(gx.shape)


@register
class ZoneMap(Map):
    """Zones of control over the span: the pitch in the provider's five channels by sixths of its
    length, the grid its thirds halve, each zone in the shirt of the team that began more than
    `share` of the player possessions there, as Opta Analyst's zones of control fill theirs, and
    empty where neither did or too few began there to say.

    share  the share of a zone's possessions a team needs, over a half
    least  the fewest possessions a zone is read on; None takes the fewest at which one more
           possession moves its share by less than the band between the two teams' `share`,
           10 at 55%
    """

    name = "zone_map"
    citation = ("SkillCorner's player possessions (Dynamic Events specification, p. 6) by the "
                "zones of the provider's channels and thirds")
    pinned_by = (
        "tests/test_maps.py::test_a_zone_takes_the_team_with_more_than_its_share_of_possessions",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, span: Span = "match", team: str = "home", share: float = 0.55,
                 least: int | None = None) -> None:
        super().__init__(span, team)
        if not 0.5 < share < 1:
            raise ValueError(f"share is over a half and under 1, not {share!r}")
        self.share = share
        # one possession more moves the share of a zone of n by 1 / (n + 1) at the most, under the
        # band between the two shares, 2 (share - 0.5) wide, from n = floor(1 / band) on; the
        # 1e-9 keeps 1 / 0.1 from rounding down to 9
        self.least = floor(1 / (2 * (share - 0.5)) + 1e-9) if least is None else int(least)

    def credit(self) -> str:
        return "Player possessions by SkillCorner"

    def definition(self, ctx: Context) -> str:
        return (f"A zone takes the colour of the team that began more than {self.share:.0%} of "
                f"the player possessions in it, and none where neither did or fewer than "
                f"{self.least} began there")

    def title(self, ctx: Context) -> str:
        return "Zones of control"

    def zones(self, ctx: Context) -> pd.DataFrame:
        """Each zone, (x0, x1, y0, y1) in the map's frame, with how many possessions each team
        began in it."""
        from mplsoccer import Pitch
        s = self.stretch(ctx)
        pp = (_within(_scene(ctx).events, "player_possession", s) if s is not None
              else _scene(ctx).events.iloc[:0]).dropna(subset=["x_start", "y_start"])
        xy = _turned(pp, ("x_start", "y_start"), sign(ctx.match, self.team, pp["period"]))
        m = ctx.match
        d = Pitch(pitch_type="skillcorner", pitch_length=m.pitch_length,
                  pitch_width=m.pitch_width).dim
        xs = np.linspace(-m.pitch_length / 2, m.pitch_length / 2, 7)
        ys = np.array([-m.pitch_width / 2, d.penalty_area_bottom, d.six_yard_bottom,
                       d.six_yard_top, d.penalty_area_top, m.pitch_width / 2])
        # a start on or past the pitch's edge, which the tracking never clips, counts in the
        # zone at that edge
        ys = np.sort(ys)
        ix = np.clip(np.searchsorted(xs, xy[:, 0], "right") - 1, 0, 5)
        iy = np.clip(np.searchsorted(ys, xy[:, 1], "right") - 1, 0, 4)
        mine = (pp["team_id"] == m.team_ids[self.team]).to_numpy()
        rows = []
        for i, j in np.ndindex(6, 5):
            here = (ix == i) & (iy == j)
            rows.append((xs[i], xs[i + 1], ys[j], ys[j + 1], int((here & mine).sum()),
                         int((here & ~mine).sum())))
        return pd.DataFrame(rows, columns=["x0", "x1", "y0", "y1", "own", "other"])

    def compute(self, ctx: Context) -> Marks:
        z = self.zones(ctx)
        other = "away" if self.team == "home" else "home"
        total = z["own"] + z["other"]
        share = z["own"] / total.where(total > 0)
        held = np.where(share > self.share, self.team, np.where(share < 1 - self.share, other,
                                                                ""))
        marks = tuple(Mark("polygon", np.array([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1),
                                                (r.x0, r.y1)]), team=side,
                           text=team_name(ctx.match, side))
                      for r, side, n in zip(z.itertuples(), held, total)
                      if side and n >= self.least)
        return Marks(marks=marks, style="kit")
