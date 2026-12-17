"""The defending block: its shape, width and depth, and its lines as the provider reads them.

`Block` draws the shape SkillCorner's specification defines, "the smallest convex polygon that
contains all the players from the opponent team" (Dynamic Events specification, p. 63), as
mplsoccer's convex hull (`Pitch.convexhull`, which keeps scipy's hull and hands back its
vertices), with the goalkeeper unless asked to leave him out. Its width and depth are the team's
extent across and along the pitch at the frame, which is how the provider's phases measure a
team's width and length, the keeper included (docs/research/checks/block_sources.py), drawn as
dimension lines in the pitch's margin with their metres. The team is the one out of possession in
the phase under way, the unit the provider defines its blocks on: the tracking's own possession
column changes hands at every touch of the other team, a save or a rebound included, and the two
part on many frames (the same check).

`LastLine` draws the defending team's last line, its deepest outfield player (p. 63), across the
pitch, with how far it stands from its own goal: from the tracking at every frame, the provider's
definition recomputed, or the provider's own value for the possession under way, as asked, the
credit saying which.

`DefensiveLines` draws the provider's lines: the `defensive_structure` of the player possession
under way when the provider reads an organised defence (pp. 12-15), its rows filled with the
outfield defenders by depth at the frame (`trackviz.recompute.defensive_lines`), each line the
segments that join its players across the pitch (p. 15).

`PassLines` draws the same lines and every live passing option that breaks one (pp. 15-17, 70-74):
the option's straight path from the carrier to its player, a point where it crosses each line it
breaks, the line held flat past its end player out to a break that goes around it, and the word for
how it breaks the furthest line, "Through" between the line's players or "Around" past its end, as
the provider's metric explainers word them, which a figure sets by the option's player when asked
for words. The provider's flags say which lines an option breaks on a real frame; on a moved frame
they are not offered, and `trackviz.recompute.line_break` reads the crossing instead: the written
rule with the filters p. 17 names, which agrees with the provider's flags on most completed passes
under an organised defence (docs/research/checks/line_breaks.py). A break is drawn where the
option's straight path crosses the line at the frame, and left out on a frame where it does not.

The lines are drawn in the defending team's shirt and the breaks in the options' colour, and each
layer says in its title why it draws nothing on a frame where it has nothing to draw.

    (out,) = layers.run(layers.get("block", keeper=False), scene.at(28183))
"""
from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd
from scipy.spatial import QhullError

from . import recompute
from .layers import Context, Layer, Mark, Marks, Output, PerPlayer, register
from .possession import held

# set by eye: the dimension lines this far into the pitch's margin, their end ticks this long
# either side, and the middle of their words this far out, so a tag sits inside the margin
EXTENT_M, TICK_M, WORDS_M = 0.5, 0.4, 1.9
# the provider's lines in the words its metric explainers use
LINE_WORDS = {"first": "first line", "second_last": "second-last line", "last": "last line"}


def keepers(ctx: Context) -> set[int]:
    """The goalkeepers' ids, by their position on the match sheet."""
    roster = ctx.match.roster
    return set(roster["player_id"][roster["position"] == "GK"])


def _side(ctx: Context, team_id: object) -> str:
    return "home" if team_id == ctx.match.team_ids["home"] else "away"


@register
class Block(Layer):
    """The defending team's shape, width and depth at the frame, as one Marks in its shirt.

    keeper   the goalkeeper in the shape and its measures, as the provider measures a team
    team     "home" or "away" to draw that team's; None draws the team out of possession in the
             phase under way, and nothing while the ball is out of play
    extents  the width and the depth, as dimension lines in the pitch's margin with their metres
    """

    name = "block"
    citation = ("SkillCorner's team shape, the convex hull of a team (Dynamic Events "
                "specification, p. 63), as mplsoccer computes it")
    licence = "MIT"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_block.py::"
        "test_the_drawn_hull_holds_exactly_the_attackers_the_definition_puts_inside",
        "tests/test_block.py::test_width_and_depth_are_the_hull_s_own_extent",
    )

    def __init__(self, keeper: bool = True, team: str | None = None,
                 extents: bool = True) -> None:
        if team not in (None, "home", "away"):
            raise ValueError(f"team is 'home', 'away' or None, not {team!r}")
        self.keeper, self.team, self.extents = keeper, team, extents

    def credit(self) -> str:
        return "Team shape by mplsoccer, as SkillCorner defines it"

    def title(self, ctx: Context) -> str:
        if self._team(ctx) is None:
            return "No defensive block while the ball is out of play"
        return "Defensive block"

    def compute(self, ctx: Context) -> Marks:
        from mplsoccer import Pitch
        side = self._team(ctx)
        p = ctx.players
        p = p[p["team"] == side]
        if not self.keeper:
            p = p[~p["player_id"].isin(keepers(ctx))]
        if side is None or len(p) < 3:
            return Marks(marks=(), style="kit")
        x, y = p["x"].to_numpy(float), p["y"].to_numpy(float)
        pitch = Pitch(pitch_type="skillcorner", pitch_length=ctx.match.pitch_length,
                      pitch_width=ctx.match.pitch_width)
        try:
            hull = pitch.convexhull(x, y)[0]
        except QhullError:
            # every player on one line, players moved there say: a shape with no area, drawn as
            # none, as a team of fewer than three is
            return Marks(marks=(), style="kit")
        marks = [Mark("polygon", hull, team=side)]
        if self.extents:
            marks += _extents(x, y, side, ctx)
        return Marks(marks=tuple(marks), style="kit")

    def _team(self, ctx: Context) -> str | None:
        """The team drawn: the one asked for, or the one out of possession in the phase under
        way."""
        return self.team if self.team is not None else defending(ctx)


def defending(ctx: Context) -> str | None:
    """The team out of possession in the phase under way, the earlier where two phases share the
    frame; None while the ball is out of play."""
    if ctx.scene is None:
        raise ValueError("the defending team is read off the phase under way: serve the frame "
                         "from a trackviz.scene.Scene")
    team = ctx.scene.in_possession(int(ctx.frame["frame_id"]))
    if team is None:
        return None
    return "away" if _side(ctx, team) == "home" else "home"


def _extents(x: np.ndarray, y: np.ndarray, side: str, ctx: Context) -> list[Mark]:
    """The width and the depth of the points x, y as dimension lines in the pitch's margin: the
    depth over the top touchline, and the width beyond the goal line `side` defends, each with a
    tick at either end and its metres outside it, the width's turned to read along it."""
    home_right = ctx.match.play_direction[int(ctx.frame["period"]) - 1] == "left_to_right"
    # a team defends the goal behind it: the left one when it attacks to the right
    back = -1.0 if (side == "home") == home_right else 1.0
    top, end = ctx.match.pitch_width / 2, back * ctx.match.pitch_length / 2
    x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    over, beyond = top + EXTENT_M, end + back * EXTENT_M
    lines = [[(x0, over), (x1, over)], [(beyond, y0), (beyond, y1)]]
    lines += [[(v, over - TICK_M), (v, over + TICK_M)] for v in (x0, x1)]
    lines += [[(beyond - TICK_M, v), (beyond + TICK_M, v)] for v in (y0, y1)]
    marks = [Mark("line", np.array(xy, float), team=side) for xy in lines]
    marks.append(Mark("label", np.array([((x0 + x1) / 2, top + WORDS_M)]),
                      text=f"Depth {x1 - x0:.0f} m", team=side))
    marks.append(Mark("label", np.array([(end + back * WORDS_M, (y0 + y1) / 2)]),
                      text=f"Width {y1 - y0:.0f} m", team=side, angle=-90.0 * back))
    return marks


@register
class LastLine(Layer):
    """The defending team's last line at the frame, as one Marks in its shirt: a line across the
    pitch at its last defender, the deepest outfield opponent (Dynamic Events specification,
    p. 63), and in the margin over the top touchline how far it stands from its own goal.

    source  "tracking": the last defender in the tracking at every frame, the provider's
            definition recomputed, which agrees with its `last_defensive_line_x` on most
            possessions (docs/data_specs/sample_sizes.md) and holds on a moved frame;
            "provider": that value itself, the possession's start's and, from its last touch, its
            end's, which a moved frame does not offer
    height  the line's distance from its own goal, in the margin
    """

    name = "last_line"
    citation = ("SkillCorner's last defensive line, the deepest outfield opponent (Dynamic "
                "Events specification, p. 63), from the tracking or from its events")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_block.py::"
        "test_the_last_line_from_the_tracking_meets_the_provider_s_and_each_says_which_it_reads",
        "tests/test_recompute.py::test_every_attribute_agrees_with_the_provider_on_a_real_match",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, source: str = "tracking", height: bool = True) -> None:
        if source not in ("tracking", "provider"):
            raise ValueError(f"source is 'tracking' or 'provider', not {source!r}")
        self.source, self.height = source, height

    def credit(self) -> str:
        return ("Last line by SkillCorner" if self.source == "provider"
                else "Last line by SkillCorner's definition, from the tracking")

    def title(self, ctx: Context) -> str:
        if self._line(ctx) is None:
            return ("No defensive line: no player possession under way"
                    if self.source == "provider"
                    else "No defensive line while the ball is out of play")
        if self.absent(ctx):
            return "No defensive line: the provider's is not offered on a moved frame"
        return "Height of the defensive line"

    def absent(self, ctx: Context) -> tuple[str, ...]:
        """On a moved frame: the provider's own value, which the tracking's line replaces only
        when asked for (`source`)."""
        return ("SkillCorner's last line",) if ctx.moved and self.source == "provider" else ()

    def compute(self, ctx: Context) -> Marks:
        found = self._line(ctx)
        prov = "provider model" if self.source == "provider" else None
        if found is None or (ctx.moved and self.source == "provider"):
            return Marks(marks=(), style="kit", provenance=prov)
        side, x, height = found
        top = ctx.match.pitch_width / 2
        marks = [Mark("line", np.array([(x, -top), (x, top)]), team=side)]
        if self.height:
            marks.append(Mark("label", np.array([(x, top + WORDS_M)]),
                              text=f"{height:.0f} m from goal", team=side))
        return Marks(marks=tuple(marks), style="kit", provenance=prov)

    def _line(self, ctx: Context) -> tuple[str, float, float] | None:
        """The defending team, the line's x in the tracking's frame and its distance from its own
        goal; None where there is none to read."""
        if self.source == "provider":
            return _stamped(ctx)
        # the possession's opponents, as the provider defines the line: at a turnover's first
        # touch the phase can still be the other team's
        pp = held(ctx)
        side = (defending(ctx) if pp is None
                else "away" if _side(ctx, pp["team_id"]) == "home" else "home")
        if side is None:
            return None
        attacking = "away" if side == "home" else "home"
        period = int(ctx.frame["period"])
        home_side = ctx.match.play_direction[period - 1]
        facing = home_side if attacking == "home" else (
            "right_to_left" if home_side == "left_to_right" else "left_to_right")
        seen = recompute.Scene.of(ctx.players, attacking, facing, keepers(ctx))
        if not (seen.opponent & ~seen.keeper).any():
            return None
        x = recompute.last_defensive_line_x(seen)
        sign = 1.0 if facing == "left_to_right" else -1.0
        return side, sign * x, ctx.match.pitch_length / 2 - x


def _stamped(ctx: Context) -> tuple[str, float, float] | None:
    """The provider's last line of the player possession under way, un-mirrored onto the
    tracking: its start's, and its end's from its last frame."""
    pp = held(ctx)
    if pp is None:
        return None
    when = "end" if int(ctx.frame["frame_id"]) >= int(pp["frame_end"]) else "start"
    x, height = pp[f"last_defensive_line_x_{when}"], pp[f"last_defensive_line_height_{when}"]
    if pd.isna(x) or pd.isna(height):
        return None
    side = "away" if _side(ctx, pp["team_id"]) == "home" else "home"
    return side, float(x), float(height)


@register
class DefensiveLines(Layer):
    """The defending team's lines as the provider reads them, at the frame, as one Marks in its
    shirt: one line per row of two or more players, joining them across the pitch.

    lines  the lines drawn, by the provider's names (`recompute.LINES`): "last", nearest the
           defending team's goal, "second_last", and "first", the furthest, when there are three
    """

    name = "defensive_lines"
    citation = ("SkillCorner's defensive structure (Dynamic Events specification, pp. 12-15), "
                "its rows filled with the outfield defenders by depth")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = True
    pinned_by = (
        "tests/test_block.py::"
        "test_the_provider_s_lines_join_each_row_in_order_and_only_under_an_organised_defence",
        "tests/test_recompute.py::"
        "test_lines_fill_the_template_rows_by_depth_and_keep_those_of_two_or_more",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, lines: Collection[str] = recompute.LINES) -> None:
        unknown = set(lines) - set(recompute.LINES)
        if unknown:
            raise ValueError(f"lines are named {', '.join(recompute.LINES)}, not "
                             f"{', '.join(sorted(unknown))}")
        self.lines = tuple(lines)

    def credit(self) -> str:
        return "Defensive lines by SkillCorner"

    def title(self, ctx: Context) -> str:
        r = structure(ctx, self.lines)
        return r if isinstance(r, str) else "Defensive lines"

    def compute(self, ctx: Context) -> Marks:
        r = structure(ctx, self.lines)
        if isinstance(r, str):
            return Marks(marks=(), style="kit")
        side, lines, _ = r
        return _drawn(ctx, side, lines)


def structure(ctx: Context, names: Collection[str] = recompute.LINES
              ) -> tuple[str, dict[str, np.ndarray], recompute.Scene] | str:
    """The defending team, its lines by name among `names` (`recompute.defensive_lines`) from the
    provider's structure of the player possession under way, and the frame as the team on the
    ball sees it (`recompute.Scene`); or why there are none, in words for a title."""
    pp = held(ctx)
    if pp is None:
        return "No defensive lines: no player possession under way"
    organised = pp.get("organised_defense")
    if pd.isna(organised) or not bool(organised) or pd.isna(pp.get("defensive_structure")):
        return "No defensive lines: the provider reads no organised defence"
    attacking = _side(ctx, pp["team_id"])
    scene = recompute.Scene.of(ctx.players, attacking, pp["attacking_side"], keepers(ctx))
    try:
        lines = recompute.defensive_lines(scene, pp["defensive_structure"])
    except ValueError:
        return "No defensive lines: the structure does not fit the defenders on the pitch"
    lines = {k: v for k, v in lines.items() if k in names}
    if not lines:
        return "No defensive lines: the structure has none of the lines asked for"
    return ("away" if attacking == "home" else "home"), lines, scene


def _drawn(ctx: Context, side: str, lines: dict[str, np.ndarray]) -> Marks:
    """Each line as the segments joining its players across the pitch, in `side`'s shirt."""
    at = ctx.players.set_index("player_id")[["x", "y"]]
    return Marks(marks=tuple(Mark("line", at.loc[ids].to_numpy(float), team=side)
                             for ids in lines.values()), style="kit")


def crossing(line: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float) -> np.ndarray | None:
    """(2,) where the path from `a` to `b` first crosses a line of players `line` (n, 2), held
    flat past its end players out to `reach` metres across, as `recompute.line_crossing` reads a
    line; None where it does not cross it. It takes a crossing either way, in pitch coordinates,
    to draw it; `recompute._crossing_y` takes only the first from behind the line to beyond it, in
    the attackers' frame, to judge a break."""
    p = line[np.argsort(line[:, 1], kind="stable")]
    ext = np.vstack([[p[0, 0], -reach], p, [p[-1, 0], reach]])
    d = b - a
    first = None
    for c, e in zip(ext[:-1], np.diff(ext, axis=0)):
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12:
            continue
        s = ((c[0] - a[0]) * e[1] - (c[1] - a[1]) * e[0]) / den
        u = ((c[0] - a[0]) * d[1] - (c[1] - a[1]) * d[0]) / den
        if 0 <= s <= 1 and 0 <= u <= 1 and (first is None or s < first):
            first = s
    return None if first is None else a + first * d


def _end_passed(line: np.ndarray, hit: np.ndarray) -> np.ndarray | None:
    """(2,) the end player a crossing at `hit` lies past, out along the line held flat, or None
    where it lies between the line's players."""
    p = line[np.argsort(line[:, 1], kind="stable")]
    if hit[1] < p[0, 1]:
        return p[0]
    return p[-1] if hit[1] > p[-1, 1] else None


@register
class PassLines(Layer):
    """The defending team's lines and every passing option that breaks one, at the frame: one Marks
    of the lines in the defending team's shirt, each held flat past its end player out to where an
    option goes around it; one Marks of the breaks, each option's path from the carrier to its
    player and a point where it crosses each line it breaks; and one PerPlayer of each option's
    player's words, how it breaks the furthest line it breaks ("Through the last line"). On the
    real frames the provider's flags say which lines an option breaks and how; on a moved frame
    `recompute.line_break` says it, the package's own reading of the written rule.

    lines   the lines drawn, by the provider's names (`recompute.LINES`)
    words   how each option breaks the furthest line it breaks, by its player
    """

    name = "pass_lines"
    citation = ("SkillCorner's line breaks of each passing option (Dynamic Events specification, "
                "pp. 15-17, 70-74), on its defensive structure, its rows filled with the outfield "
                "defenders by depth")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = True
    pinned_by = (
        "tests/test_block.py::"
        "test_the_breaks_are_the_provider_s_flags_drawn_where_each_option_crosses",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, lines: Collection[str] = recompute.LINES, words: bool = True) -> None:
        unknown = set(lines) - set(recompute.LINES)
        if unknown:
            raise ValueError(f"lines are named {', '.join(recompute.LINES)}, not "
                             f"{', '.join(sorted(unknown))}")
        self.lines, self.words = tuple(lines), words

    def credit(self) -> str:
        return "Defensive lines and line breaks by SkillCorner"

    def title(self, ctx: Context) -> str:
        r = structure(ctx, self.lines)
        return r if isinstance(r, str) else "Options that break the lines"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        from .passing_options import live
        r = structure(ctx, self.lines)
        if isinstance(r, str):
            return Marks(marks=(), style="kit"), Marks(marks=(), style="line_breaks")
        side, lines, seen = r
        at = ctx.players.set_index("player_id")[["x", "y"]]
        breaks: list[Mark] = []
        held: list[Mark] = []
        said: dict[int, str] = {}
        for o in live(ctx).to_dict("records"):
            a, b = (at.loc[int(o[k])].to_numpy(float) for k in ("player_in_possession_id",
                                                                 "player_id"))
            # the lines by name, furthest first, as recompute.LINES orders them
            hits = [(name, kind, crossing(at.loc[ids].to_numpy(float), a, b,
                                          ctx.match.pitch_width))
                    for name, ids in lines.items()
                    if (kind := self._kind(o, name, ids, seen, ctx))]
            hits = [h for h in hits if h[2] is not None]
            if not hits:
                continue
            breaks.append(Mark("line", np.array([a, b]), text="Passing option that breaks a line"))
            breaks += [Mark("point", hit[None]) for _, _, hit in hits]
            held += [Mark("line", np.array([end, hit]), team=side) for name, _, hit in hits
                     if (end := _end_passed(at.loc[lines[name]].to_numpy(float), hit)) is not None]
            name, kind, _ = min(hits, key=lambda h: recompute.LINES.index(h[0]))
            said[int(o["player_id"])] = f"{kind.capitalize()} the {LINE_WORDS[name]}"
        drawn = _drawn(ctx, side, lines)
        out: list[Output] = [Marks(marks=drawn.marks + tuple(held), style="kit",
                                   heading="Defending lines"),
                             Marks(marks=tuple(breaks), style="line_breaks",
                                   heading="Line breaks")]
        if self.words and said:
            out.append(PerPlayer(values=pd.Series(said, dtype=object), style="line_breaks"))
        return tuple(out)

    @staticmethod
    def _kind(o: dict, name: str, ids: np.ndarray, seen: recompute.Scene,
              ctx: Context) -> str | None:
        """How the option breaks the line `name`, "through" or "around": the provider's flag on a
        real frame, `recompute.line_break` from the carrier to the option's player on a moved
        one."""
        if not ctx.moved:
            flag = o.get(f"{name}_line_break")
            kind = o.get(f"{name}_line_break_type")
            return kind if isinstance(kind, str) and not pd.isna(flag) and bool(flag) else None
        a, b = (seen.at(int(o[k])) for k in ("player_in_possession_id", "player_id"))
        return recompute.line_break(ids, seen, seen, a, b)
