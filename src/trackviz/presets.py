"""The provider's own filters, as presets: the compositions SkillCorner's articles write out over
the dynamic events (drawing and escaping pressure, stepping forward, inside passes, diagonal
options and the rest), each with its article and credited to the provider.

A preset is a named filter over one match's events. `Preset.select` reads the whole match's
events, since some chain one event to another as the articles do: an option to the possession it
happened in, and a received option to the receiver's possession, the one that comes next after the
passer's (`received`). Where an article names a flag in words, the column read for it is the
package's choice, named in the preset's rule. Two of what the articles write are not presets: the
centre-backs' recovery runs, for which the article gives no filter, and the scouting thresholds,
ten high-block engagements per 30 minutes and the 70/30 weights, which are rates over a season;
the scouting presets are the events those rates count. A preset reaches a figure two ways:
`apply` keeps, among a frame's events of the preset's type, only those it selects, so any layer
reading the frame's events draws only them; and the timeline marks where each one falls.

    p = presets.get("drawing_pressure")
    ids = p.select(scene.events)            # the possessions that drew pressure
    ctx = presets.apply(scene.at(28162), p)  # a frame keeping only those among its possessions
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import pandas as pd

from . import events as ev
from .layers import Context

HIGH = ("high_pressure", "very_high_pressure")
HARD = ("hard", "very_hard")
CENTRAL = ("center", "half_space_left", "half_space_right")
MIDFIELD = ("DM", "LDM", "RDM", "LM", "RM", "AM", "CM")
REGAIN = ("direct_regain", "indirect_regain", "direct_disruption", "indirect_disruption")
# the articles' thresholds: 2 s held, 8 m of progression, 30 m of line height, 5 m covered, an
# xShot of 0.5, 20 to 60 degrees, 20 km/h, 70 degrees and 5 m for the third man, and the
# specification's "dangerous", an xThreat above 0.02 (p. 67)
HELD_S, PROGRESS_M, LINE_M, COVERED_M, XSHOT = 2.0, 8.0, 30.0, 5.0, 0.5
DIAGONAL, CHANNEL_KMH, THIRD_MAN, THIRD_MAN_M, DANGEROUS = (20.0, 60.0), 20.0, 70.0, 5.0, 0.02

Rule = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Preset:
    """One of the provider's filters: `name` its key, `words` how a figure names it, the
    `event_type` it keeps, the `article` and its `path` under skillcorner.com/articles/, and its
    `rule`, a boolean per event of the match (`select` reads it on rows of `event_type` only)."""

    name: str
    words: str
    event_type: str
    article: str
    path: str
    rule: Rule

    def select(self, events: pd.DataFrame) -> pd.Index:
        """The event_ids of the match's `events` that meet the preset."""
        mine = events["event_type"] == self.event_type
        keep = mine & self.rule(events).fillna(False).astype(bool)
        return pd.Index(events.loc[keep, "event_id"])

    def credit(self) -> str:
        """The caption's words for it: what it is, and whose filter."""
        return f"{self.words}, a filter by SkillCorner"


def apply(ctx: Context, preset: Preset | str) -> Context:
    """The context with its events of the preset's type kept only where the preset selects them,
    read over the whole match's events (the frame's scene), every other event as it was."""
    if ctx.scene is None:
        raise ValueError("a preset reads the whole match: serve the frame from a Scene")
    p = get(preset)
    e = ctx.events
    if e.empty:
        return ctx
    keep = (e["event_type"] != p.event_type) | e["event_id"].isin(p.select(ctx.scene.events))
    return replace(ctx, events=e[keep])


def received(events: pd.DataFrame) -> pd.Series:
    """Each received option's receiver possession, by the option's event_id: the player possession
    that comes next after the passer's and is the option's player's; missing where the next one is
    someone else's, a deflection or a duel won by another player."""
    pp = events[events["event_type"] == "player_possession"].sort_values(
        ["frame_start", "event_id"], kind="stable")
    following = pd.Series(pp["event_id"].shift(-1).to_numpy(), index=pp["event_id"].to_numpy())
    owner = pp.set_index("event_id")["player_id"]
    o = events[(events["event_type"] == "passing_option") & (events["received"] == True)]  # noqa: E712
    nxt = following.reindex(o[ev.LINKS["possession"]]).to_numpy()
    mine = pd.Series(nxt).map(owner).to_numpy() == o["player_id"].to_numpy()
    return pd.Series(nxt[mine], index=o["event_id"].to_numpy()[mine], dtype=object)


def _of(events: pd.DataFrame, column: str, link: pd.Series) -> pd.Series:
    """`column` of the event each row links to through `link` (row event_id -> event_id)."""
    by_id = events.set_index("event_id")[column]
    return events["event_id"].map(link).map(by_id)


def _possession(events: pd.DataFrame, column: str) -> pd.Series:
    """`column` of the possession each row happened in."""
    by_id = events.set_index("event_id")[column]
    return events[ev.LINKS["possession"]].map(by_id)


def _progress(e: pd.DataFrame) -> pd.Series:
    """Metres the ball moves towards the goal along the attack, the carry's or the pass's to its
    reception, whichever is more; the events are on the tracking, so each row is turned back to
    attack +x with its own side (`trackviz.events`)."""
    s = ev.sign(e["attacking_side"].fillna("left_to_right"))
    carry = s * (e["x_end"] - e["x_start"])
    passed = s * (e["player_targeted_x_reception"] - e["x_end"])
    return pd.concat([carry, passed], axis=1).max(axis=1)


def _drawing(e: pd.DataFrame) -> pd.Series:
    return ((e["start_type"] == "pass_reception")
            & e["overall_pressure_start"].isin(("no_pressure", "low_pressure"))
            & (e["duration"] >= HELD_S) & e["overall_pressure_end"].isin(HIGH))


def _escaped(e: pd.DataFrame) -> pd.Series:
    return ((e["start_type"] == "pass_reception") & e["overall_pressure_start"].isin(HIGH)
            & e["space_constraint_start"].isin(HARD)
            & e["overall_pressure_end"].isin(("medium_pressure", "low_pressure", "no_pressure")))


def _dangerous(e: pd.DataFrame) -> pd.Series:
    return (e["overall_pressure_start"].isin(HIGH)
            & ((e["end_type"] == "shot")
               | ((e["end_type"] == "pass") & (e["player_targeted_xthreat"] > DANGEROUS))))


def _progressive(e: pd.DataFrame) -> pd.Series:
    # "a pass or carry": a possession ending in a pass, or carried (`carry`)
    return ((e["start_type"] == "pass_reception") & e["overall_pressure_start"].isin(HIGH)
            & ((e["end_type"] == "pass") | (e["carry"] == True))  # noqa: E712
            & (_progress(e) >= PROGRESS_M))


def _tight(e: pd.DataFrame) -> pd.Series:
    return ((e["start_type"] == "pass_reception") & e["overall_pressure_start"].isin(HIGH)
            & e["space_constraint_start"].isin(HARD) & e["passing_option_ease_start"].isin(HARD)
            & (((e["end_type"] == "pass") & (e["pass_outcome"] == "successful"))
               | (e["end_type"] == "foul_suffered")))


def _line_and_channel(e: pd.DataFrame) -> pd.Series:
    return (e["last_defensive_line_height_start"] > LINE_M) & e["channel_start"].isin(CENTRAL)


def _stepping(e: pd.DataFrame) -> pd.Series:
    return _line_and_channel(e) & (e["trajectory_direction"] == "forward")


def _covering(e: pd.DataFrame) -> pd.Series:
    return (_line_and_channel(e) & (e["trajectory_direction"] == "backward")
            & (e["distance_covered"] > COVERED_M) & (e["goal_side_start"] == True))  # noqa: E712


def _low_block(e: pd.DataFrame) -> pd.Series:
    return e["team_out_of_possession_phase_type"] == "low_block"


def _box(e: pd.DataFrame) -> pd.Series:
    return (e["penalty_area_start"] == True) & e["channel_start"].isin(CENTRAL) & _low_block(e)  # noqa: E712


def _goal(e: pd.DataFrame) -> pd.Series:
    return (e["xshot_player_possession_max"] >= XSHOT) & _low_block(e)


def _inside(e: pd.DataFrame) -> pd.Series:
    return ((e["pass_outcome"] == "successful") & (e["high_pass"] == False)  # noqa: E712
            & e["furthest_line_break"].isin(("first", "second_last"))
            & (e["furthest_line_break_type"] == "through")
            & e["team_in_possession_phase_type"].isin(("build_up", "create")))


def _inside_pressed(e: pd.DataFrame) -> pd.Series:
    return _inside(e) & e["overall_pressure_end"].isin(("medium_pressure", *HIGH))


def _midfielder(e: pd.DataFrame) -> pd.Series:
    return e["player_position"].isin(MIDFIELD)


def _outside(e: pd.DataFrame) -> pd.Series:
    # "inside_defensive_shape_end false for the option and for the carrier's possession"
    return (_midfielder(e) & (e["team_in_possession_phase_type"] == "create")
            & (e["inside_defensive_shape_end"] == False)  # noqa: E712
            & (_possession(e, "inside_defensive_shape_end") == False)  # noqa: E712
            & (e["interplayer_direction"] != "forward")
            & (e["interplayer_distance_range"] != "long"))


def _diagonal(e: pd.DataFrame) -> pd.Series:
    return (_midfielder(e) & (e["inside_defensive_shape_start"] == True)  # noqa: E712
            & e["interplayer_angle"].abs().between(*DIAGONAL)
            & (e["n_opponents_bypassed"] >= 1))


def _channel(e: pd.DataFrame) -> pd.Series:
    return (_midfielder(e)
            & e["associated_off_ball_run_subtype"].isin(("behind", "cross_receiver"))
            & e["channel_start"].isin(CENTRAL) & (e["speed_avg"] >= CHANNEL_KMH))


def _to_finish(e: pd.DataFrame) -> pd.Series:
    # "whose resulting possession passes or carries into a finish phase": the receiver's
    # possession, its next phase in possession
    return _outside(e) & (_of(e, "current_team_in_possession_next_phase_type", received(e))
                          == "finish")


def _diagonal_received(e: pd.DataFrame) -> pd.Series:
    return _diagonal(e) & (e["received"] == True)  # noqa: E712


def _third_man(e: pd.DataFrame) -> pd.Series:
    # the receiver's possession after a diagonal option received, played first time or quickly
    # across, at more than 70 degrees, to a team-mate 5 m away or more
    diagonals = e.loc[_diagonal_received(e).fillna(False).to_numpy(), "event_id"]
    after = received(e).reindex(diagonals).dropna()
    quick = (e["one_touch"] == True) | (e["quick_pass"] == True)  # noqa: E712
    return (e["event_id"].isin(after.to_numpy()) & quick
            & (e["pass_angle"].abs() > THIRD_MAN) & (e["interplayer_distance"] >= THIRD_MAN_M))


def _channel_received(e: pd.DataFrame) -> pd.Series:
    return _channel(e) & (e["received"] == True)  # noqa: E712


def _high_block(e: pd.DataFrame) -> pd.Series:
    return e["team_out_of_possession_phase_type"] == "high_block"


def _hunting(e: pd.DataFrame) -> pd.Series:
    return _high_block(e) & (e["force_backward"] == True)  # noqa: E712


def _stealing(e: pd.DataFrame) -> pd.Series:
    return _high_block(e) & e["end_type"].isin(REGAIN)


def _intense(e: pd.DataFrame) -> pd.Series:
    return (e["event_subtype"].isin(("pressing", "pressure"))
            & e["speed_avg_band"].isin(("hsr", "sprinting")))


_CB =("Game Intelligence Applied: Analyzing Centre-Backs Defensive Behaviour, 7 May 2026",
       "game-intelligence-applied-analyzing-centre-backs-defensive-behaviour")
_OUT = ("Game Intelligence Applied: Centre-Backs Playing Out From the Back, 21 May 2026",
        "game-intelligence-applied-2-centre-backs-playing-out-from-the-back")
_MID = ("Game Intelligence Applied: Analyzing Midfielders' Off-ball Positioning, 20 Aug 2026",
        "gi-applied-analyzing-midfielders-off-ball-positioning")
_IMPACT = ("Game Intelligence Applied: Midfielders, From Positioning to Impact, 27 Aug 2026",
           "game-intelligence-applied-midfielders-from-positioning-to-impact")
_SCOUT = ("Contextual Scouting: Pressing Playmakers, 6 Aug 2025; A Pressing No. 8 in Women's "
          "Football, 18 Aug 2026", "contextual-scouting-pressing-playmakers and "
          "contextual-scouting-a-pressing-no-8-in-womens-football")

PRESETS = {p.name: p for p in (
    Preset("drawing_pressure", "Drawing pressure", "player_possession",
           "Metric Explainer: Drawing Pressure, 20 May 2026", "metric-explainer-drawing-pressure",
           _drawing),
    Preset("escaped_pressure", "Escaped pressure", "player_possession",
           "Metric Explainer: Escaped Pressure, 27 May 2026", "metric-explainer-escaped-pressure",
           _escaped),
    Preset("dangerous_under_pressure", "Dangerous action under intense pressure",
           "player_possession",
           "Metric Explainer: Dangerous Actions Under Intense Pressure, 13 May 2026",
           "dangerous-action-under-intense-pressure", _dangerous),
    Preset("progressive_under_pressure", "Progressive action under intense pressure",
           "player_possession",
           "Metric Explainer: Progressive Actions Under Intense Pressure, 3 Jun 2026",
           "metric-explainer-progressive-actions-under-intense-pressure", _progressive),
    Preset("tight_space_retained", "Tight space retained under intense pressure",
           "player_possession",
           "Metric Explainer: Tight Space Retained Under Intense Pressure, 11 Jun 2026",
           "metric-explainer-tight-space-retained-under-intense-pressure", _tight),
    Preset("stepping_forward", "Stepping forward", "on_ball_engagement", *_CB, _stepping),
    Preset("covering_in_behind", "Covering space in behind", "on_ball_engagement", *_CB,
           _covering),
    Preset("protecting_the_box", "Protecting the penalty area", "on_ball_engagement", *_CB,
           _box),
    Preset("protecting_the_goal", "Protecting the goal", "on_ball_engagement", *_CB, _goal),
    Preset("inside_passes", "Inside passes", "player_possession", *_OUT, _inside),
    Preset("inside_passes_pressed", "Inside passes under pressure", "player_possession", *_OUT,
           _inside_pressed),
    Preset("outside_the_block", "Outside the block", "passing_option", *_MID, _outside),
    Preset("diagonal_inside_the_block", "Diagonal inside the block", "passing_option", *_MID,
           _diagonal),
    Preset("channel_runs", "Channel runs", "passing_option", *_MID, _channel),
    Preset("outside_the_block_to_finish", "Outside the block, into the finish",
           "passing_option", *_IMPACT, _to_finish),
    Preset("diagonal_received", "Diagonal inside the block, received", "passing_option",
           *_IMPACT, _diagonal_received),
    Preset("third_man", "Third-man pass after a diagonal", "player_possession", *_IMPACT,
           _third_man),
    Preset("channel_run_received", "Channel run, received", "passing_option", *_IMPACT,
           _channel_received),
    Preset("high_block_engagements", "Engagements in a high block", "on_ball_engagement",
           *_SCOUT, _high_block),
    Preset("hunting", "Forcing the carrier back in a high block", "on_ball_engagement", *_SCOUT,
           _hunting),
    Preset("stealing", "Regains and disruptions in a high block", "on_ball_engagement",
           *_SCOUT, _stealing),
    Preset("intense_pressing", "Pressing at high speed", "on_ball_engagement", *_SCOUT,
           _intense),
)}


def get(name: str | Preset) -> Preset:
    """A preset by name, or the preset itself."""
    if isinstance(name, Preset):
        return name
    if name not in PRESETS:
        raise KeyError(f"no preset {name!r}; the provider's are {', '.join(PRESETS)}")
    return PRESETS[name]


def counts(events: pd.DataFrame) -> pd.Series:
    """How many events of the match each preset selects, by name."""
    return pd.Series({n: len(p.select(events)) for n, p in PRESETS.items()}, dtype=int)


