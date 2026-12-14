"""Dynamic events placed on the tracking.

In SkillCorner's events every row is mirrored for its own team to attack +x. `attacking_side` is
the direction that team attacks in that period, and for an on-ball engagement the team is the
engaging one. The mirror is a half-turn, both coordinates negated; the tracking is never mirrored.
Un-mirrored with its own row's side, an event lands on its player in the tracking
(docs/data_specs/sample_sizes.md, "Events on the tracking").

Only absolute positions turn. Distances, heights and deltas along the attack are the same in either
frame and are left as they are. Angles are left as they are too, relative to the attack, and drawn
on the tracking a right-to-left row's angle turns by 180 degrees.

`links` and `story` read the provider's pointers from one event to another, and `passing_moments`
follows them to the frame each option, run and possession was valued at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POSITIONS = (("x_start", "y_start"), ("x_end", "y_end"),
             ("player_in_possession_x_start", "player_in_possession_y_start"),
             ("player_in_possession_x_end", "player_in_possession_y_end"),
             ("player_targeted_x_pass", "player_targeted_y_pass"),
             ("player_targeted_x_reception", "player_targeted_y_reception"))
LINES = ("last_defensive_line_x_start", "last_defensive_line_x_end")
_SIGN = {"left_to_right": 1.0, "right_to_left": -1.0}


def sign(attacking_side: pd.Series) -> np.ndarray:
    """+1 for a row whose team attacks left to right, -1 for right to left."""
    s = attacking_side.map(_SIGN)
    if s.isna().any():
        raise ValueError(f"unknown attacking_side values: {sorted(set(attacking_side[s.isna()]))}")
    return s.to_numpy()


def unmirror(events: pd.DataFrame) -> pd.DataFrame:
    """A copy of `events` with every position it carries in the tracking's frame."""
    out = events.copy()
    s = sign(events["attacking_side"])
    for col in [c for pair in POSITIONS for c in pair] + list(LINES):
        if col in out.columns:
            out[col] = s * out[col].to_numpy(float)
    return out


def active(events: pd.DataFrame, frame_id: int) -> pd.DataFrame:
    """The events under way at `frame_id`: frame_start <= frame_id <= frame_end."""
    return events[(events["frame_start"] <= frame_id) & (frame_id <= events["frame_end"])]


def player_possession(active: pd.DataFrame) -> pd.Series | None:
    """The player possession under way among the `active` events, the latest to start if two meet
    on a frame; None between possessions, with the ball in flight or loose. Whatever asks who is on
    the ball reads it here, so every layer agrees on it."""
    if active.empty or "event_type" not in active:
        return None
    held = active[active["event_type"] == "player_possession"]
    return None if held.empty else held.sort_values("frame_start", kind="stable").iloc[-1]


def carrier(active: pd.DataFrame) -> int | None:
    """The player of the player possession under way among the `active` events
    (`player_possession`); None between possessions."""
    pp = player_possession(active)
    return None if pp is None else int(pp["player_id"])


# The provider writes four links from an event to another event of the same match, and every one
# resolves to an event of the right type on every match (tests/test_events.py).
LINKS = {"possession": "associated_player_possession_event_id",
         "run": "associated_off_ball_run_event_id",
         "targeted option": "targeted_passing_option_event_id",
         "affected option": "affected_line_breaking_passing_option_id"}


def links(events: pd.DataFrame) -> pd.DataFrame:
    """The move as a graph: one row per link, event_id -> linked_event_id, with its kind.

    A run, an on-ball engagement or a passing option points at the possession it happened in; an
    option at the run that made it; a possession at the option it targeted; an engagement at the
    carrier's most likely line-breaking option it bore on. With `phase_index` on every event, this
    is the whole story of a move, from its phase to the option the carrier chose. Ids are strings
    such as `8_12`, which `int` would turn into 812 without raising.
    """
    parts = [pd.DataFrame({"event_id": events.loc[events[col].notna(), "event_id"].to_numpy(),
                           "linked_event_id": events[col].dropna().to_numpy(), "kind": kind})
             for kind, col in LINKS.items() if col in events.columns]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["event_id", "linked_event_id", "kind"])


def passing_moments(events: pd.DataFrame) -> pd.Series:
    """The passing moment of each option, run and possession, its frame indexed by event_id, NaN
    where there is none (Dynamic Events specification, p. 10).

    An option's is its `peak_passing_option_frame`: the pass if it was targeted, else the frame
    that maximises score x xThreat x xPass while the score is above 0.6. A run's is that of the
    option that names it, since the provider stamps a run's values at the passing moment but
    delivers the frame on the option only; a run no option names has none. A possession's is its
    last frame when it ends in a pass, the frame of the pass, its targeted option's peak where it
    has one (tests/test_scene.py checks every such possession of a match).
    """
    kind = events["event_type"]
    out = pd.Series(np.nan, index=events["event_id"].to_numpy(), dtype=float)
    options = events[kind == "passing_option"]
    out[options["event_id"].to_numpy()] = options["peak_passing_option_frame"].to_numpy(float)
    made = options.dropna(subset=[LINKS["run"]]).set_index(LINKS["run"])
    runs = events.loc[kind == "off_ball_run", "event_id"]
    runs = runs[runs.isin(made.index)].to_numpy()
    out[runs] = made.loc[runs, "peak_passing_option_frame"].to_numpy(float)
    passes = events[(kind == "player_possession") & (events["end_type"] == "pass")]
    out[passes["event_id"].to_numpy()] = passes["frame_end"].to_numpy(float)
    return out


def story(events: pd.DataFrame, possession_id: str) -> pd.DataFrame:
    """One player possession and every event the provider ties to it, in order of start: the
    passing options, off-ball runs and on-ball engagements that happened in it. The option the
    carrier chose is the one its `targeted_passing_option_event_id` names, and every row carries
    its `phase_index`."""
    mine = (events["event_id"] == possession_id) | (events[LINKS["possession"]] == possession_id)
    return events[mine].sort_values(["frame_start", "event_id"], kind="stable")
