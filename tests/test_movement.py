"""movement.py: each player's trail into the frame, cut where the tracking breaks and never across a
half, the velocity at the frame only, and every element a keyword."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers
from trackviz.io import Match
from trackviz.movement import Movement
from trackviz.scene import Scene

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})


def _scene():
    """Frames 0-39 the first half, 40-59 the second, its clock starting at 3.0 s, under the first
    half's last second, as the second half's 45:00 sits under the first half's added time. Player
    1 runs along x at 5 m/s and jumps 5 m between frames 24 and 25, a broken track; player 2
    stands still and is missing at frame 15."""
    f = np.arange(60)
    frames = pd.DataFrame({"frame_id": f, "period": np.where(f < 40, 1, 2),
                           "clock_s": np.where(f < 40, f * 0.1, 3.0 + (f - 40) * 0.1)})
    one = pd.DataFrame({"frame_id": f, "player_id": 1, "x": 0.5 * f + 5.0 * (f >= 25), "y": 0.0})
    two = pd.DataFrame({"frame_id": f[f != 15], "player_id": 2, "x": -20.0, "y": 3.0})
    pl = pd.concat([one, two]).merge(frames[["frame_id", "period"]])
    pl["team"] = np.where(pl["player_id"] == 1, "home", "away")
    pl["vx"], pl["vy"] = np.where(pl["player_id"] == 1, 5.0, 0.0), 0.0
    pl["vx_causal"], pl["vy_causal"] = pl["vx"] - 1.0, 0.0
    pl = pl.sort_values("frame_id", kind="stable", ignore_index=True)
    return Scene(MATCH, frames.set_index("frame_id", drop=False), pl, pd.DataFrame(),
                 pd.DataFrame())


def _ctx(scene, f, moved=frozenset()):
    return layers.Context(MATCH, scene.frames.loc[f], scene.between(f, f), moved=moved,
                          scene=scene)


def _points(f, **options):
    (out,) = layers.run(Movement(**options), _ctx(_scene(), f))
    return out


def _frames(out, pid):
    return out.points.loc[out.points["player_id"] == pid, "frame_id"].tolist()


def test_a_trail_is_the_last_seconds_into_the_frame_with_the_velocity_at_it_alone():
    out = _points(20, trail_s=1.0)
    assert out.style == "kit" and out.provenance == "measured"
    assert _frames(out, 1) == list(range(10, 21))
    p = out.points.set_index(["player_id", "frame_id"])
    assert p.loc[(1, 20), "vx"] == 5.0 and p["vx"].drop([(1, 20), (2, 20)]).isna().all()


def test_a_trail_ends_where_the_tracking_breaks_or_is_missing():
    """The 5 m jump between 24 and 25 is 50 m/s, past MAX_SPEED_MS; player 2 is missing at 15."""
    assert _frames(_points(30), 1) == list(range(25, 31))
    assert _frames(_points(20), 2) == list(range(16, 21))


def test_a_trail_never_crosses_the_half_though_the_frame_ids_run_on():
    out = _points(41)
    assert _frames(out, 1) == [40, 41]


def test_every_element_is_a_keyword():
    assert "vx" not in _points(20, arrows=False).points
    p = _points(20, causal=True).points.set_index(["player_id", "frame_id"])
    assert p.loc[(1, 20), "vx"] == 4.0
    assert set(_points(20, players=[2]).points["player_id"]) == {2}
    assert _frames(_points(20, trail_s=0.5, ahead_s=0.3), 1) == list(range(15, 24))
    assert _frames(_points(20, trail_s=0.0), 1) == [20]
    with pytest.raises(ValueError, match="seconds"):
        Movement(trail_s=-1)


def test_the_arrows_are_drawn_for_the_players_named_and_the_trails_for_all():
    p = _points(20, arrows=[2]).points.set_index(["player_id", "frame_id"])
    assert set(p.index.get_level_values("player_id")) == {1, 2}
    assert p.loc[(2, 20), "vx"] == 0.0 and np.isnan(p.loc[(1, 20), "vx"])
    assert _points(20, arrows=()).points["vx"].isna().all()


def test_it_is_found_by_name_and_not_offered_on_a_moved_frame():
    assert isinstance(layers.get("movement", trail_s=1.0), Movement)
    assert layers.run(Movement(), _ctx(_scene(), 20, moved=frozenset({1}))) == ()


def test_its_standard_title_names_the_movement_whatever_its_seconds_and_arrows():
    ctx = _ctx(_scene(), 20)
    assert Movement().title(ctx) == Movement(trail_s=1.5, arrows=False).title(ctx) == (
        "Player movement")


def test_a_frame_built_by_hand_draws_the_frame_and_its_arrows():
    ctx = layers.Context(MATCH, pd.Series({"frame_id": 3, "period": 1, "clock_s": 0.3}),
                         pd.DataFrame({"frame_id": 3, "player_id": [7], "team": ["home"],
                                       "x": [1.0], "y": [2.0], "vx": [3.0], "vy": [4.0]}))
    (out,) = layers.run(Movement(), ctx)
    assert out.points[["frame_id", "x", "vx", "vy"]].values.tolist() == [[3, 1.0, 3.0, 4.0]]


@requires_data
def test_a_real_frame_gives_its_22_the_tracked_rows_of_the_last_three_seconds():
    """The control is the plain filter over the players table: at 28183 of 1996435 every player
    is tracked through the last 3 s, 31 frames at 10 fps, with a velocity at the frame."""
    scene = Scene.load(1996435)
    (out,) = layers.run(layers.get("movement"), scene.at(28183))
    p = out.points
    assert p["player_id"].nunique() == 22 and (p.groupby("player_id").size() == 31).all()
    rows = scene.players[scene.players["frame_id"].between(28153, 28183)]
    got = p.sort_values(["player_id", "frame_id"]).reset_index(drop=True)
    want = rows.sort_values(["player_id", "frame_id"]).reset_index(drop=True)
    assert np.array_equal(got[["x", "y"]].to_numpy(), want[["x", "y"]].to_numpy(float))
    assert p["vx"].notna().sum() == 22 and (p.loc[p["vx"].notna(), "frame_id"] == 28183).all()
