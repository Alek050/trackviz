"""The match on one axis of tracking frames: phases as bands, goals and substitutions as marks.

This is what the 3D viewer's scrubber draws. A goal has a frame where the events mark one, a player
possession followed by `goal_for` or `goal_against`, and the team it counts for is read from the
running score, since the label does not name the side that scored: a `goal_against` can be the
scoring side's own shot, which the sheet gives as an own goal by the other side. The events do not
mark every goal the scores add up to. A substitution is where the match sheet's frames for a player
start after kick-off or end before the final frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import Match

COLUMNS = ["kind", "frame_start", "frame_end", "team_id", "label"]


def timeline(match: Match, phases: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per mark, in order of frame: `kind` is phase, goal, on or off.

    A phase row spans its frames, carries the team in possession and is labelled with that team's
    phase type. A goal sits on the last frame of the possession it ended, for the scoring team,
    labelled with the scorer or "own goal". On and off rows sit on the player's first and last
    frame on the pitch, labelled with the player's short name.
    """
    ph = phases.dropna(subset=["frame_start", "frame_end"])
    bands = pd.DataFrame({"kind": "phase", "frame_start": ph.frame_start, "frame_end": ph.frame_end,
                          "team_id": ph.team_in_possession_id,
                          "label": ph.team_in_possession_phase_type})

    pp = events[(events.event_type == "player_possession")
                & events.game_interruption_after.isin(["goal_for", "goal_against"])]
    own = (pp.game_interruption_after == "goal_against").to_numpy()
    names = match.roster.set_index("player_id").short_name
    goals = pd.DataFrame({"kind": "goal", "frame_start": pp.frame_end, "frame_end": pp.frame_end,
                          "team_id": _scorers(match, events, pp),
                          "label": ["own goal" if o else names.get(p, "") for p, o in
                                    zip(pp.player_id, own)]})

    r = match.roster.dropna(subset=["start_frame"])
    first, last = r.start_frame.min(), r.end_frame.max()
    # The sheet's frames, never its clock minutes, which half-time misplaces.
    came_on, went_off = r[r.start_frame > first], r[r.end_frame < last]
    subs = pd.concat([
        pd.DataFrame({"kind": "on", "frame_start": came_on.start_frame,
                      "frame_end": came_on.start_frame, "team_id": came_on.team_id,
                      "label": came_on.short_name}),
        pd.DataFrame({"kind": "off", "frame_start": went_off.end_frame,
                      "frame_end": went_off.end_frame, "team_id": went_off.team_id,
                      "label": went_off.short_name})])
    out = pd.concat([bands, goals, subs], ignore_index=True)
    out = out.astype({"frame_start": "int64", "frame_end": "int64", "team_id": "int64"})
    return out.sort_values(["frame_start", "kind"], kind="stable").reset_index(drop=True)[COLUMNS]


def _scorers(match: Match, events: pd.DataFrame, goals: pd.DataFrame) -> list[int]:
    """The team each goal counts for: the one whose score has gone up at the first event, from the
    scoring possession on, that shows a score other than the last one before it. The possession's
    own row can already carry the new score. The label does not say it; the score does. With no new
    score after it, the possession's own team."""
    home, away = match.team_ids["home"], match.team_ids["away"]
    ev = events.dropna(subset=["frame_start", "team_score"]).sort_values("frame_start",
                                                                         kind="stable")
    is_home = (ev.team_id == home).to_numpy()
    mine, theirs = ev.team_score.to_numpy(), ev.opponent_team_score.to_numpy()
    score = np.column_stack([np.where(is_home, mine, theirs), np.where(is_home, theirs, mine)])
    frame = ev.frame_start.to_numpy()
    out = []
    for team, start in zip(goals.team_id, goals.frame_start):
        k = np.searchsorted(frame, start, side="left")
        before = score[k - 1] if k else np.zeros(2)
        changed = score[k:][(score[k:] != before).any(axis=1)]
        out.append(team if not len(changed) else (home if changed[0, 0] > before[0] else away))
    return out
