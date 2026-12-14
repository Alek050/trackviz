"""whatif.py: a frame with players moved on it, flagged and typed as the cache types it, the way
back to the real frame, where each moved player really was, and the provider's attributes
recomputed on the players as they stand."""
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from trackviz import layers, recompute, whatif
from trackviz.io import Match

ROSTER = pd.DataFrame({"player_id": [1, 2, 3, 4], "team": ["home", "home", "away", "away"],
                       "jersey_number": [1, 9, 1, 4], "position": ["GK", "CF", "GK", "CB"],
                       "short_name": ["A. Keeper", "B. Nine", "C. Keeper", "D. Four"]})
FRAME, PIERIAS, BARNETT, YULL, KLIMALA, HOLLMAN = 28163, 51005, 50949, 51646, 17231, 133852


def _ctx() -> layers.Context:
    """Four players as the cache carries them: float32, with both velocities and their speeds."""
    match = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
                  ROSTER, {})
    frame = pd.Series({"frame_id": 5, "period": 1, "ball_x": 0.0, "ball_y": 0.0, "ball_z": 0.1})
    p = pd.DataFrame({"frame_id": 5, "player_id": [1, 2, 3, 4], "team": ROSTER["team"],
                      "x": [-50.0, 10.0, 50.0, 30.0], "y": [0.0, 5.0, 0.0, -5.0],
                      "vx": [0.0, 3.0, 0.0, -1.0], "vy": [0.0, 4.0, 0.0, 0.0]})
    p["vel"] = np.hypot(p["vx"], p["vy"])
    for c in ("vx", "vy", "vel"):
        p[f"{c}_causal"] = p[c] * 0.5
    floats = [c for c in p if c not in ("frame_id", "player_id", "team")]
    return layers.Context(match, frame, p.astype({c: "float32" for c in floats}))


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


def test_a_moved_player_stands_where_he_is_put_keeps_his_velocity_and_is_flagged():
    """Player 2 moved to (12, 6): only his position changes, every column keeps the cache's
    float32 with no warning from pandas, he is flagged, and the frame he came from is untouched.
    A second move adds to the flags."""
    ctx = _ctx()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = whatif.move(ctx, {2: (12.0, 6.0)})
    assert moved.moved == frozenset({2}) and not ctx.moved
    assert (moved.players.dtypes == ctx.players.dtypes).all()
    was, now = (c.players.set_index("player_id") for c in (ctx, moved))
    assert tuple(now.loc[2, ["x", "y"]]) == (12.0, 6.0) and tuple(was.loc[2, ["x", "y"]]) == (
        10.0, 5.0)
    pd.testing.assert_frame_equal(now.drop(index=2), was.drop(index=2))
    pd.testing.assert_series_equal(now.loc[2].drop(["x", "y"]), was.loc[2].drop(["x", "y"]))
    assert whatif.move(moved, {np.int64(4): (29.0, -5.0)}).moved == frozenset({2, 4})


def test_a_velocity_given_with_the_move_replaces_the_one_drawn_and_the_one_a_model_reads():
    """(x, y, vx, vy): the centred velocity and the causal one both take it, with its speed, 5 for
    (3, -4); a frame that carries no velocity takes the position alone."""
    moved = whatif.move(_ctx(), {4: (29.0, -5.0, 3.0, -4.0)}).players.set_index("player_id")
    for suffix in ("", "_causal"):
        assert tuple(moved.loc[4, [f"vx{suffix}", f"vy{suffix}", f"vel{suffix}"]]) == (
            3.0, -4.0, 5.0)
    bare = replace(_ctx(), players=_ctx().players[["frame_id", "player_id", "team", "x", "y"]])
    got = whatif.move(bare, {4: (29.0, -5.0, 3.0, -4.0)}).players
    assert list(got.columns) == ["frame_id", "player_id", "team", "x", "y"]


def test_a_move_of_nobody_on_the_frame_or_to_no_place_is_refused():
    with pytest.raises(KeyError, match=r"\[99\] are not on frame 5"):
        whatif.move(_ctx(), {99: (0.0, 0.0)})
    for spot in ((1.0,), (1.0, 2.0, 3.0), (np.nan, 0.0)):
        with pytest.raises(ValueError, match="moves to"):
            whatif.move(_ctx(), {2: spot})


def test_a_frame_with_no_scene_has_no_real_frame_to_read():
    moved = whatif.move(_ctx(), {2: (12.0, 6.0)})
    assert whatif.displacement(moved).empty and not whatif.origins(moved).marks
    assert whatif.arrows(moved).points.empty
    with pytest.raises(ValueError, match="scene"):
        whatif.real(moved)


@requires_data
def test_the_way_back_is_the_real_frame_value_by_value(scene):
    """Moved and brought back, frame 28163 of 1996435 is the frame the scene serves: its players,
    its frames row and its events, each equal value by value, and nobody flagged."""
    real = scene.at(FRAME)
    back = whatif.real(whatif.move(real, {PIERIAS: (-32.5, 3.5), BARNETT: (-31.0, 11.5, 1.0, 0.0)}))
    pd.testing.assert_frame_equal(back.players, real.players)
    pd.testing.assert_series_equal(back.frame, real.frame)
    pd.testing.assert_frame_equal(back.events, real.events)
    assert not back.moved and back.scene is scene


@requires_data
def test_each_moved_player_is_set_against_where_he_really_was(scene):
    """Pierias to (-32.5, 3.5), Barnett onto his own spot with another velocity: each one's real
    spot is the tracking's, the metres between the two worked out here; Pierias gets a dashed
    line and a dot in his team's shirt and no arrow, since he runs as he did, and Barnett an
    arrow and no line."""
    real = scene.at(FRAME)
    at = scene.players[scene.players["frame_id"] == FRAME].set_index("player_id")
    here = tuple(float(v) for v in at.loc[BARNETT, ["x", "y"]])
    ctx = whatif.move(real, {PIERIAS: (-32.5, 3.5), BARNETT: (*here, 1.0, -2.0)})
    d = whatif.displacement(ctx)
    assert set(d.index) == {PIERIAS, BARNETT} and (d["team"] == "away").all()
    x0, y0 = (float(v) for v in at.loc[PIERIAS, ["x", "y"]])
    assert tuple(d.loc[PIERIAS, ["x0", "y0", "x", "y"]]) == pytest.approx((x0, y0, -32.5, 3.5))
    assert d.loc[PIERIAS, "metres"] == pytest.approx(np.hypot(-32.5 - x0, 3.5 - y0))
    assert d.loc[BARNETT, "metres"] == 0.0
    assert d["moved_velocity"].to_dict() == {PIERIAS: False, BARNETT: True}
    spots = whatif.origins(ctx)
    assert [(m.kind, m.team) for m in spots.marks] == [("line", "away"), ("point", "away")]
    assert (spots.style, spots.provenance) == ("kit", "moved")
    assert spots.marks[0].xy == pytest.approx(np.array([[x0, y0], [-32.5, 3.5]]))
    assert spots.marks[1].xy == pytest.approx(np.array([[x0, y0]]))
    runs = whatif.arrows(ctx)
    assert runs.provenance == "moved" and runs.points.to_dict("records") == [
        {"player_id": BARNETT, "frame_id": FRAME, "x": pytest.approx(here[0]),
         "y": pytest.approx(here[1]), "vx": 1.0, "vy": -2.0}]
    assert whatif.displacement(real).empty and not whatif.origins(real).marks


@requires_data
def test_the_provider_s_attributes_are_recomputed_on_the_players_as_they_stand(scene):
    """On the real frame every event under way gets what `recompute.event_attributes` gives it on
    the tracking's own rows, the path docs/data_specs/audit_samples.py takes. Moved, they follow
    the players: Yull behind the ball leaves the carrier one opponent fewer ahead, and Barnett
    1 m from Klimala is the striker's nearest opponent, both worked out here."""
    real = scene.at(FRAME)
    att = whatif.attributes(real)
    rows = scene.players[scene.players["frame_id"] == FRAME]
    roster = scene.match.roster.set_index("player_id")
    keepers = set(roster.index[roster["position"] == "GK"])
    assert len(att) == len(real.events) >= 5
    for e in real.events[["event_id", "event_type", "player_id", "player_targeted_id",
                          "player_in_possession_id", "attacking_side"]].itertuples(index=False):
        view = recompute.Scene.of(rows, roster["team"][e.player_id], e.attacking_side, keepers)
        want = recompute.event_attributes(e, view, scene.match.pitch_length)
        got = att.loc[e.event_id].dropna().drop(["event_type", "player_id"]).to_dict()
        assert got == {k.removesuffix("_start"): v for k, v in want.items()}
    by = att.reset_index().set_index(["event_type", "player_id"])["event_id"]
    held, option = by["player_possession", HOLLMAN], by["passing_option", KLIMALA]
    at = rows.set_index("player_id")
    ahead = int(att.loc[held, "n_opponents_ahead"])
    # Sydney attack -x here: Yull stands ahead of the carrier, and at x = -15 he is behind him
    assert at.loc[YULL, "x"] < at.loc[HOLLMAN, "x"] < -15.0
    behind = whatif.attributes(whatif.move(real, {YULL: (-15.0, float(at.loc[YULL, "y"]))}))
    assert behind.loc[held, "n_opponents_ahead"] == ahead - 1
    assert att.loc[option, "separation"] > 2.0
    kx, ky = (float(v) for v in at.loc[KLIMALA, ["x", "y"]])
    close = whatif.attributes(whatif.move(real, {BARNETT: (kx, ky + 1.0)}))
    assert close.loc[option, "separation"] == pytest.approx(1.0, abs=1e-5)


@requires_data
def test_a_layer_recomputes_on_the_moved_frame_or_leaves_it(scene):
    """The players' Voronoi cells recompute: tagged moved, 22 cells that still tile the pitch,
    some of another size. The movement does not, and `run` gives nothing for it."""
    def area(xy):
        x, y = xy.T
        return float(abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2)
    real = scene.at(FRAME)
    ctx = whatif.move(real, {PIERIAS: (-32.5, 3.5)})
    regions = layers.get("dominant_regions")
    (was,), (now,) = layers.run(regions, real), layers.run(regions, ctx)
    assert (was.provenance, now.provenance) == ("derived", "moved")
    areas = [[area(m.xy) for m in o.marks] for o in (was, now)]
    pitch = scene.match.pitch_length * scene.match.pitch_width
    assert len(areas[0]) == len(areas[1]) == 22 and not np.allclose(areas[0], areas[1])
    assert sum(areas[0]) == pytest.approx(pitch) and sum(areas[1]) == pytest.approx(pitch)
    assert layers.run(layers.get("movement"), ctx) == ()
