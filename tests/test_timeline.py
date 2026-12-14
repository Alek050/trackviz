"""timeline.py: phases, goals and substitutions on one axis of frames."""
import pandas as pd
from conftest import requires_data

from trackviz import timeline
from trackviz.io import Match
from trackviz.io import skillcorner as sc


def _match() -> Match:
    roster = pd.DataFrame({"player_id": [1, 2, 3], "team_id": [10, 10, 20], "team": ["home"] * 2
                           + ["away"], "short_name": ["A", "B", "C"],
                           "start_frame": pd.array([0, 50, 0], dtype="Int64"),
                           "end_frame": pd.array([49, 99, 99], dtype="Int64")})
    return Match(match_id=1, pitch_length=105.0, pitch_width=68.0,
                 play_direction=("left_to_right", "right_to_left"),
                 team_ids={"home": 10, "away": 20}, roster=roster, sheet={})


def test_a_goal_counts_for_whoever_the_score_moves_to_even_when_its_row_already_has_it():
    """The scoring row carries the new score; the one before it the old one."""
    phases = pd.DataFrame({"frame_start": [0], "frame_end": [99], "team_in_possession_id": [10],
                           "team_in_possession_phase_type": ["build_up"]})
    events = pd.DataFrame({
        "event_type": ["player_possession"] * 3, "team_id": [10, 20, 20], "player_id": [1, 3, 3],
        "frame_start": [5, 20, 60], "frame_end": [10, 20, 70],
        "game_interruption_after": [None, "goal_for", None],
        "team_score": [0, 1, 1], "opponent_team_score": [0, 0, 0]})
    got = timeline.timeline(_match(), phases, events)
    assert got.kind.tolist() == ["phase", "goal", "off", "on"]
    goal = got[got.kind == "goal"].iloc[0]
    assert (goal.team_id, goal.label, goal.frame_start) == (20, "C", 20)
    assert got[got.kind == "on"].label.tolist() == ["B"]
    assert got[got.kind == "off"].label.tolist() == ["A"]


@requires_data
def test_the_own_goal_of_2016236_counts_for_the_side_it_went_in_for():
    """Its row is the scoring side's possession, labelled goal_against; the sheet says 3-2."""
    mid = 2016236
    match = sc.read_match(mid)
    got = timeline.timeline(match, sc.read_phases(mid), sc.read_events(mid))
    goals = got[got.kind == "goal"]
    by_team = goals.team_id.value_counts()
    assert (by_team[match.team_ids["home"]], by_team[match.team_ids["away"]]) == (3, 2)
    assert goals[goals.label == "own goal"].team_id.tolist() == [match.team_ids["home"]]
