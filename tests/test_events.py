"""events.py: the half-turn that places an event on the tracking, the events under way at a frame,
and the links that make a move."""
import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from trackviz import events
from trackviz.io import skillcorner as sc


def test_a_right_to_left_row_turns_every_position_and_nothing_else():
    ev = pd.DataFrame({"attacking_side": ["left_to_right", "right_to_left"],
                       "x_start": 10.0, "y_start": -5.0,
                       "player_targeted_x_reception": 20.0, "player_targeted_y_reception": 3.0,
                       "last_defensive_line_x_end": 30.0, "separation_start": 2.0})
    out = events.unmirror(ev)
    assert out.loc[0].equals(ev.loc[0])
    turned = ["x_start", "y_start", "player_targeted_x_reception", "player_targeted_y_reception",
              "last_defensive_line_x_end"]
    assert out.loc[1, turned].tolist() == [-10.0, 5.0, -20.0, -3.0, -30.0]
    assert out.loc[1, "separation_start"] == 2.0


def test_an_unknown_attacking_side_is_refused():
    with pytest.raises(ValueError, match="attacking_side"):
        events.sign(pd.Series(["left_to_right", "sideways"]))


def test_active_keeps_the_events_under_way_at_the_frame_ends_included():
    ev = pd.DataFrame({"frame_start": [0, 5, 10], "frame_end": [4, 10, 12]})
    assert events.active(ev, 10).index.tolist() == [1, 2]
    assert events.active(ev, 4).index.tolist() == [0]


def test_the_possession_under_way_is_the_latest_to_start_and_its_player_the_carrier():
    """Where two possessions meet on a frame the later one is under way and its player carries the
    ball; with a run alone under way, or nothing, there is none."""
    ev = pd.DataFrame({"event_id": ["a", "b", "r"],
                       "event_type": ["player_possession", "player_possession", "off_ball_run"],
                       "player_id": [7, 9, 4], "frame_start": [10, 12, 11],
                       "frame_end": [14, 20, 25]})
    assert events.player_possession(events.active(ev, 11))["event_id"] == "a"
    assert events.player_possession(events.active(ev, 13))["event_id"] == "b"
    assert events.carrier(events.active(ev, 13)) == 9 and events.carrier(events.active(ev, 11)) == 7
    for frame in (22, 30):
        assert events.player_possession(events.active(ev, frame)) is None
        assert events.carrier(events.active(ev, frame)) is None


def test_links_follow_each_of_the_providers_pointers():
    ev = pd.DataFrame({"event_id": ["a", "b", "c"],
                       "associated_player_possession_event_id": [None, "a", "a"],
                       "targeted_passing_option_event_id": ["b", None, None]})
    got = sorted(map(tuple, events.links(ev)[["event_id", "linked_event_id", "kind"]].to_numpy()))
    assert got == [("a", "b", "targeted option"), ("b", "a", "possession"),
                   ("c", "a", "possession")]


def test_the_passing_moment_follows_the_option_the_run_and_the_pass():
    """An option is valued at its peak frame, a run at the peak of the option that names it, a
    possession at its last frame when it ends in a pass; a run no option names, a possession that
    ends otherwise and an engagement have none."""
    ev = pd.DataFrame({
        "event_id": ["pp1", "pp2", "po1", "po2", "r1", "r2", "obe"],
        "event_type": ["player_possession", "player_possession", "passing_option",
                       "passing_option", "off_ball_run", "off_ball_run", "on_ball_engagement"],
        "end_type": ["pass", "shot", None, None, None, None, None],
        "frame_end": [120, 300, 125, 140, 118, 160, 110],
        "peak_passing_option_frame": [np.nan, np.nan, 120, 131, np.nan, np.nan, np.nan],
        "associated_off_ball_run_event_id": [None, None, None, "r1", None, None, None]})
    got = events.passing_moments(ev)
    assert got.to_dict() == pytest.approx({"pp1": 120, "pp2": np.nan, "po1": 120, "po2": 131,
                                           "r1": 131, "r2": np.nan, "obe": np.nan},
                                          nan_ok=True)


@requires_data
def test_every_link_resolves_to_an_event_of_the_right_type_in_the_same_match():
    """On every match, each pointer lands on an event of its own match and kind."""
    target = {"possession": "player_possession", "run": "off_ball_run",
              "targeted option": "passing_option", "affected option": "passing_option"}
    for mid in sc.match_ids():
        ev = sc.read_events(mid, columns=["event_id", "event_type", *events.LINKS.values()])
        got = events.links(ev)
        to = got.linked_event_id.map(ev.set_index("event_id").event_type)
        assert len(got) > 3000 and (to == got.kind.map(target)).all(), mid


@requires_data
def test_unmirrored_events_start_on_their_player_in_the_tracking():
    """On a match whose events sit exactly on the tracking, so a wrong sign would show at once."""
    mid = 1874553
    _, players = sc.read_tracking(mid)
    ev = events.unmirror(sc.read_events(mid, columns=["player_id", "frame_start", "x_start",
                                                      "y_start", "attacking_side"]))
    at = players.set_index(["frame_id", "player_id"])[["x", "y"]].reindex(
        pd.MultiIndex.from_arrays([ev.frame_start.astype(int), ev.player_id.astype(int)]))
    gap = np.hypot(*(at.to_numpy() - ev[["x_start", "y_start"]].to_numpy()).T)
    gap = gap[~np.isnan(gap)]
    assert len(gap) > 4000 and (ev.attacking_side == "right_to_left").any()
    assert np.percentile(gap, 99) < 0.01


@requires_data
def test_a_story_holds_the_possession_and_everything_that_happened_in_it():
    ev = sc.read_events(1996435)
    pp = ev[(ev.event_type == "player_possession") & ev.targeted_passing_option_event_id.notna()]
    p = pp.iloc[len(pp) // 2]
    got = events.story(ev, p.event_id)
    assert p.event_id in set(got.event_id)
    assert p.targeted_passing_option_event_id in set(got.event_id)
    others = got[got.event_id != p.event_id]
    assert len(others) and (others[events.LINKS["possession"]] == p.event_id).all()
    assert got.frame_start.is_monotonic_increasing
