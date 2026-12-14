"""recompute.py: each attribute on a scene worked out by hand, and all of them against the
provider's own values on a real match."""
import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from trackviz import recompute
from trackviz.io import skillcorner as sc

KEEPERS = {3, 15}
DISTANCES = {"separation_start", "distance_to_player_in_possession_start",
             "interplayer_distance_start", "last_defensive_line_x_start"}


def _players() -> pd.DataFrame:
    """Home attacks +x: 1 sits inside the away block, 2 behind it; 15 is the away keeper."""
    rows = [(1, "home", 15, 0), (2, "home", -5, 0), (3, "home", -50, 0), (4, "home", 27, 2),
            (11, "away", 0, 10), (12, "away", 0, -10), (13, "away", 30, 10), (14, "away", 30, -10),
            (15, "away", 50, 0)]
    return pd.DataFrame(rows, columns=["player_id", "team", "x", "y"]).astype({"x": float,
                                                                              "y": float})


def _event(kind, player, target=np.nan, carrier=np.nan) -> pd.Series:
    return pd.Series({"event_type": kind, "player_id": player, "player_targeted_id": target,
                      "player_in_possession_id": carrier})


def test_the_home_view_of_the_frame_worked_out_by_hand():
    """1 has two opponents ahead, 13 and 14: the keeper does not count."""
    home = recompute.Scene.of(_players(), "home", "left_to_right", KEEPERS)
    assert np.isclose(recompute.separation(home, 1), np.sqrt(325))
    assert recompute.inside_defensive_shape(home, 1)
    assert not recompute.inside_defensive_shape(home, 2)
    assert recompute.n_opponents_ahead(home, 1) == 2
    assert recompute.n_teammates_ahead(home, 2) == 2
    assert recompute.last_defensive_line_x(home) == 30.0
    assert np.isclose(recompute.distance(home, 1, 4), np.sqrt(148))
    assert recompute.location(home, 4, 1) == "ahead" and recompute.location(home, 2, 1) == "behind"


def test_the_same_line_is_three_metres_either_side_of_the_carrier():
    frame = pd.DataFrame({"player_id": [1, 2, 3, 4], "team": "home",
                          "x": [0.0, 3.0, 2.99, -3.0], "y": 0.0})
    scene = recompute.Scene.of(frame, "home", "left_to_right", set())
    assert [recompute.location(scene, p, 1) for p in (2, 3, 4)] == ["ahead", "same_line", "behind"]


def test_the_last_defender_is_the_deepest_outfield_opponent_with_the_keeper_off_his_line():
    """p. 63: the last defender, here not the second-last opponent that sets the offside line."""
    frame = pd.DataFrame({"player_id": [1, 11, 12, 15], "team": ["home", "away", "away", "away"],
                          "x": [0.0, 30.0, 25.0, 10.0], "y": 0.0})
    scene = recompute.Scene.of(frame, "home", "left_to_right", {15})
    assert recompute.last_defensive_line_x(scene) == 30.0


def test_a_team_attacking_right_to_left_sees_the_frame_turned():
    away = recompute.Scene.of(_players(), "away", "right_to_left", KEEPERS)
    assert np.allclose(away.at(13), [-30.0, -10.0])
    assert recompute.goal_side(away, 13, 4, pitch_length=105.0)
    assert recompute.n_player_targeted_opponents_within(away, 4) == 0
    assert recompute.n_player_targeted_opponents_within(away, 4, radius=10.0) == 1
    with pytest.raises(KeyError):
        away.at(99)


def test_event_attributes_are_the_ones_checked_for_each_event_type():
    home = recompute.Scene.of(_players(), "home", "left_to_right", KEEPERS)
    away = recompute.Scene.of(_players(), "away", "right_to_left", KEEPERS)
    pp = recompute.event_attributes(_event("player_possession", 1), home, 105.0)
    assert set(pp) == {"separation_start", "inside_defensive_shape_start",
                       "n_opponents_ahead_start", "n_teammates_ahead_start",
                       "last_defensive_line_x_start"}
    obe = recompute.event_attributes(_event("on_ball_engagement", 13, target=4), away, 105.0)
    assert set(obe) == {"interplayer_distance_start", "goal_side_start",
                        "n_player_targeted_opponents_within_5m_start"}
    target_gone = _event("on_ball_engagement", 13, target=99)
    assert recompute.event_attributes(target_gone, away, 105.0) == {}
    po = recompute.event_attributes(_event("passing_option", 4, carrier=1), home, 105.0)
    assert po["location_to_player_in_possession_start"] == "ahead"
    assert set(po) == {"separation_start", "distance_to_player_in_possession_start",
                       "location_to_player_in_possession_start"}


def _block(back_x=(30.0, 30.0, 30.0, 30.0)) -> recompute.Scene:
    """Home attacks +x against an away 4-4-2: backs 21-24, midfield 25-28, forwards 29-30 and
    keeper 31."""
    rows = ([(21 + i, "away", x, y) for i, (x, y) in enumerate(zip(back_x, (-20, -7, 7, 20)))]
            + [(25 + i, "away", 15.0, y) for i, y in enumerate((-18, -6, 6, 18))]
            + [(29, "away", 0.0, -5.0), (30, "away", 0.0, 5.0), (31, "away", 50.0, 0.0),
               (1, "home", 20.0, 0.0)])
    frame = pd.DataFrame(rows, columns=["player_id", "team", "x", "y"]).astype({"y": float})
    return recompute.Scene.of(frame, "home", "left_to_right", {31})


def test_lines_fill_the_template_rows_by_depth_and_keep_those_of_two_or_more():
    scene = _block()
    lines = recompute.defensive_lines(scene, 442)
    assert {k: v.tolist() for k, v in lines.items()} == {
        "last": [21, 22, 23, 24], "second_last": [25, 26, 27, 28], "first": [29, 30]}
    assert set(recompute.defensive_lines(scene, 4411)) == {"last", "second_last"}
    with pytest.raises(ValueError):
        recompute.defensive_lines(scene, 441)


def test_a_pass_breaks_a_line_through_or_around_and_only_forward_around_it():
    """Through the back four and around them; nothing for a pass around at 76 degrees off the
    attack, one still behind the line, or one the line stepped past."""
    scene = _block()
    back = recompute.defensive_lines(scene, 442)["last"]

    def brk(a, b, at_reception=scene):
        return recompute.line_break(back, scene, at_reception, np.array(a, float),
                                    np.array(b, float))
    assert brk((20, 0), (40, 3)) == "through"
    assert brk((20, 25), (40, 30)) == "around"
    assert brk((28, 22), (31, 34)) is None
    assert brk((20, 0), (29, 0)) is None
    assert brk((20, 0), (40, 3), _block(back_x=(45.0,) * 4)) is None


def test_a_pass_through_two_players_more_than_30_m_apart_breaks_nothing():
    """p. 17: the provider drops a pass through two defenders 30 m apart; the full-backs, 21 and
    24, stand 40 m apart."""
    scene = _block()
    wide = np.array([21, 24])
    a, b = np.array([20.0, 0.0]), np.array([40.0, 3.0])
    assert recompute.line_crossing(wide, scene, scene, a, b) == ("through", 40.0)
    assert recompute.line_break(wide, scene, scene, a, b) is None
    assert recompute.line_break(wide, scene, scene, a, b, through_gap_m=np.inf) == "through"


def test_a_line_bends_with_its_players_so_it_breaks_before_the_deepest_one():
    """p. 17: received between the two wide centre-backs, behind the deepest defender."""
    scene = _block(back_x=(32.0, 28.0, 28.0, 32.0))
    back = recompute.defensive_lines(scene, 442)["last"]
    ball = np.array([20.0, 0.0]), np.array([29.5, 0.0])
    assert recompute.line_break(back, scene, scene, *ball) == "through"


@requires_data
def test_every_attribute_agrees_with_the_provider_on_a_real_match():
    """At least 0.9 on each; each attribute's agreement over every match together is in
    docs/data_specs/sample_sizes.md, "Provider attributes recomputed from the tracking"."""
    mid = 1996435
    match = sc.read_match(mid)
    _, players = sc.read_tracking(mid, match=match)
    compared = [*DISTANCES, "inside_defensive_shape_start", "n_opponents_ahead_start",
                "n_teammates_ahead_start", "location_to_player_in_possession_start",
                "goal_side_start", "n_player_targeted_opponents_within_5m_start"]
    ev = sc.read_events(mid, columns=["event_type", "player_id", "frame_start", "attacking_side",
                                      "player_targeted_id", "player_in_possession_id", *compared])
    roster = match.roster.set_index("player_id")
    keepers = set(roster.index[roster.position == "GK"])
    at = dict(tuple(players[players.frame_id.isin(ev.frame_start)].groupby("frame_id")))
    agree = {k: [] for k in compared}
    for r in ev.itertuples(index=False):
        pos = at.get(r.frame_start)
        if pos is None or r.player_id not in pos.player_id.to_numpy():
            continue
        scene = recompute.Scene.of(pos, roster.team[r.player_id], r.attacking_side, keepers)
        for key, mine in recompute.event_attributes(r, scene, match.pitch_length).items():
            given = getattr(r, key)
            if pd.isna(given):
                continue
            if key in DISTANCES:
                agree[key].append(abs(mine - given) <= 0.5)
            elif isinstance(mine, bool):
                agree[key].append(mine == bool(given))
            elif isinstance(mine, str):
                agree[key].append(mine.lower() == str(given).lower())
            else:
                agree[key].append(float(mine) == float(given))
    for key, hits in agree.items():
        assert len(hits) > 500 and np.mean(hits) >= 0.9, (key, len(hits), np.mean(hits))
