"""On-ball engagements as SkillCorner records them: a defender pressing, pressuring or containing
the player on the ball, from the provider's GNN-LSTM (Dynamic Events specification, pp. 8, 20-22),
and the pressing chains they form (pp. 86-87).

Each engagement under way is a lane in the pressure's red from the defender to the carrier, and its
type is a word in the provider's own terms, which a figure sets by the defender when asked for
words. What else the provider records of
it goes off the pitch, in the defender's row of the table beside it: where it stands in its pressing
chain and how the chain ended, and by keyword what the engagement did, which beside the pitch
outgrows the table's column on some frames; the carrier's chances of losing the ball
and of a shot, which every engagement on his possession repeats, are his, in
`trackviz.possession`. On the pitch, each defender's run
into the engagement, from the frame he went above 15 km/h (`frame_physical_start`, p. 8), is a
trail; the chain is a line through where each of its engagements began so far, a point on each,
its place in the chain in the table, since a number on the pitch would cover the players; and the
carrier's most likely line-breaking option it bore on (pp. 85-86) is a line from the carrier to that
option's player, struck through.

An engagement's coordinates are mirrored for the engaging team, so each is placed with its own
`attacking_side` (`trackviz.events`). Every value is the provider's model, so nothing is offered on
a moved frame.

    lanes, words, *rest = layers.run(layers.get("engagements"), scene.at(4511))
"""
from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from .layers import Context, Layer, Mark, Marks, Output, Paths, PerPair, PerPlayer, register

# the provider's subtypes in the words of its out-of-possession articles
WORDS = {"pressing": "Pressing", "pressure": "Pressure", "counter_press": "Counter press",
         "recovery_press": "Recovery press", "other": "Other"}
# what an engagement did, the provider's flags in the words of its articles (pp. 44-46)
DID = {"stop_possession_danger": "Stopped the danger",
       "reduce_possession_danger": "Reduced the danger", "force_backward": "Forced back",
       "beaten_by_possession": "Beaten on the ball", "beaten_by_movement": "Beaten off the ball"}
# set by eye: every lane one width, as no value sets it; the strike across a taken option, metres
LANE_VALUE, STRIKE_M = 0.35, 1.6


def engaged(ctx: Context) -> pd.DataFrame:
    """The engagements under way at the frame whose defender and carrier are both on it."""
    ev = ctx.events
    if ev.empty or "event_type" not in ev:
        return ev.iloc[:0]
    on = set(ctx.players["player_id"])
    e = ev[ev["event_type"] == "on_ball_engagement"]
    return e[e["player_id"].isin(on) & e["player_in_possession_id"].isin(on)]


def _flag(e: pd.DataFrame, col: str) -> np.ndarray:
    if col not in e:
        return np.zeros(len(e), bool)
    return e[col].astype("boolean").fillna(False).to_numpy(bool)


@register
class Engagements(Layer):
    """The on-ball engagements at the frame: a PerPair of lanes from each defender to the carrier;
    a PerPlayer of each engagement's type as a word by its defender, with his row of the table;
    and, as the keywords ask, Paths of each defender's run into it, Marks of its pressing chain so
    far, and Marks of the line-breaking option it took away.

    subtypes  the provider's subtypes drawn, by its names (WORDS); None for all five
    trails    each defender's run into the engagement, from the frame he went above 15 km/h
    chain     the pressing chain so far, a line through where its engagements began, a point each
    taken     the carrier's most likely line-breaking option it bore on, struck through
    outcome   what each engagement did (DID) as the table's Outcome column; beside the pitch the
              table then outgrows its column on some frames
    """

    name = "engagements"
    citation = ("SkillCorner's on-ball engagements and pressing chains (Dynamic Events "
                "specification, pp. 8, 20-22 and 84-87), placed on the tracking")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = False
    pinned_by = (
        "tests/test_engagements.py::"
        "test_the_chain_so_far_sits_where_each_engagement_began_on_its_defender",
        "tests/test_data_contract.py::test_attacking_side_is_the_direction_of_the_rows_own_team",
    )

    def __init__(self, subtypes: Collection[str] | None = None, trails: bool = True,
                 chain: bool = True, taken: bool = True, outcome: bool = False) -> None:
        unknown = set(subtypes or ()) - set(WORDS)
        if unknown:
            raise ValueError(f"subtypes are named {', '.join(WORDS)}, not "
                             f"{', '.join(sorted(unknown))}")
        self.subtypes = None if subtypes is None else frozenset(subtypes)
        self.trails, self.chain, self.taken, self.outcome = trails, chain, taken, outcome

    def credit(self) -> str:
        return "On-ball engagements and pressing chains by SkillCorner"

    def title(self, ctx: Context) -> str:
        if self._engaged(ctx).empty:
            return "No defender engaging the ball"
        return "Defenders engaging the ball"

    def _engaged(self, ctx: Context) -> pd.DataFrame:
        e = engaged(ctx)
        return e if self.subtypes is None else e[e["event_subtype"].isin(self.subtypes)]

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        e = self._engaged(ctx)
        key = {"A defender engaging the carrier": LANE_VALUE}
        pairs = pd.DataFrame({"from_id": e["player_id"].astype(int).to_numpy(),
                              "to_id": e["player_in_possession_id"].astype(int).to_numpy(),
                              "value": LANE_VALUE})
        out: list[Output] = [PerPair(pairs=pairs, style="pressure", key=key,
                                     heading="Engagements")]
        if e.empty:
            return tuple(out)
        cells, table = self._cells(e, self.outcome)
        words = pd.Series([WORDS[s] for s in e["event_subtype"]],
                          index=e["player_id"].astype(int).to_numpy(), dtype=object)
        out.append(PerPlayer(values=words[~words.index.duplicated()], style="pressure",
                             cells=cells, table=table, heading="Each engaging defender"))
        if self.trails:
            out += self._trails(ctx, e)
        if self.chain:
            out += self._chains(ctx, e)
        if self.taken:
            out += self._taken(ctx, e)
        return tuple(out)

    @staticmethod
    def _cells(e: pd.DataFrame, outcome: bool) -> tuple[pd.DataFrame, dict[str, str]]:
        """Each defender's row: his place in the chain and how it ended, and with `outcome` what
        the engagement did."""
        index = e["index_in_pressing_chain"].to_numpy(float)
        length = e["pressing_chain_length"].to_numpy(float)
        ended = e["pressing_chain_end_type"].to_numpy(object)
        chain = [f"{i:.0f} of {n:.0f}" + (f", {x}" if isinstance(x, str) else "")
                 if np.isfinite(i) and np.isfinite(n) else "" for i, n, x in zip(index, length,
                                                                                 ended)]
        cells = pd.DataFrame({"Chain": chain}, index=e["player_id"].astype(int).to_numpy())
        if outcome:
            flags = np.column_stack([_flag(e, c) for c in DID])
            cells["Outcome"] = [" · ".join(w for w, f in zip(DID.values(), row) if f)
                                for row in flags]
        return cells[~cells.index.duplicated()], dict.fromkeys(cells.columns, "")

    @staticmethod
    def _trails(ctx: Context, e: pd.DataFrame) -> list[Output]:
        """Each defender's tracked path from the frame he went above 15 km/h to the frame, where
        that frame comes before the engagement's start."""
        t = int(ctx.frame["frame_id"])
        parts = []
        for row in e.itertuples():
            a = int(row.frame_physical_start)
            if a >= t or ctx.scene is None:
                continue
            p = ctx.scene.between(a, t)
            parts.append(p.loc[p["player_id"] == row.player_id, ["player_id", "frame_id", "x",
                                                                 "y"]])
        if not parts:
            return []
        return [Paths(points=pd.concat(parts, ignore_index=True), style="pressure",
                      heading="Run into the engagement")]

    @staticmethod
    def _chains(ctx: Context, e: pd.DataFrame) -> list[Output]:
        """Each pressing chain under way as a line through where its engagements began so far, in
        order, a point on each start; each one's place in the chain is in its defender's row."""
        if ctx.scene is None:
            return []
        t = int(ctx.frame["frame_id"])
        ev = ctx.scene.events
        marks: list[Mark] = []
        for index in e.loc[_flag(e, "pressing_chain"), "pressing_chain_index"].dropna().unique():
            # defenders engaging the carrier at once mostly share their place in the chain, the
            # provider's simultaneous flag, so a chain can hold more engagements than its length:
            # the line goes through every one of them, in order of start
            steps = ev[(ev["event_type"] == "on_ball_engagement")
                       & (ev["pressing_chain_index"] == index) & (ev["frame_start"] <= t)
                       ].sort_values("frame_start", kind="stable")
            xy = steps[["x_start", "y_start"]].to_numpy(float)
            if len(xy) >= 2:
                marks.append(Mark("line", xy, text="Pressing chain, where each press began"))
            marks += [Mark("point", p[None]) for p in xy]
        return [Marks(marks=tuple(marks), style="pressure", heading="Pressing chain")] if marks \
            else []

    @staticmethod
    def _taken(ctx: Context, e: pd.DataFrame) -> list[Output]:
        """The carrier's most likely line-breaking option each engagement bore on, where its player
        is on the frame: a line from the carrier to him, struck through at its middle."""
        if ctx.scene is None or "affected_line_breaking_passing_option_id" not in e:
            return []
        options = ctx.scene.events.set_index("event_id")
        at = ctx.players.set_index("player_id")[["x", "y"]]
        marks: list[Mark] = []
        for carrier, option in e[["player_in_possession_id",
                                  "affected_line_breaking_passing_option_id"]].dropna().to_numpy():
            target = options.at[option, "player_id"] if option in options.index else None
            if target is None or int(target) not in at.index:
                continue
            a, b = at.loc[int(carrier)].to_numpy(float), at.loc[int(target)].to_numpy(float)
            u = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
            # the strike crosses the lane at 45 degrees: u plus its normal is a diagonal of
            # length sqrt(2), brought to 1 so the strike is STRIKE_M long
            n, mid = (np.array([-u[1], u[0]]) + u) / np.sqrt(2), (a + b) / 2
            marks += [Mark("line", np.array([a, b]), text="Line-breaking option it took away"),
                      Mark("line", np.array([mid - n * STRIKE_M / 2, mid + n * STRIKE_M / 2]))]
        return [Marks(marks=tuple(marks), style="line_breaks", heading="Option taken away")] \
            if marks else []
