"""pressing.py: Pressing Intensity with the roles the paper gives. On the synthetic frame of
docs/research/checks/unravel_pressing_intensity.py each chance is Eq. 1-4 worked by hand, and
unravelsports' own model, which passes the team on the ball as the pressers, gives other numbers;
the ball merges into the carrier as the larger chance, unless its step is faster than the library's
cap; a defender under the active-pressing speed presses no one; the lanes keep the pairs at or
above the floor and the rings the pressure, one minus the chance that no defender reaches the
attacker; and on a real frame the lanes run from the team out of possession to the team on it."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, pressing
from trackviz.io import Match

pytest.importorskip("unravel")

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2, 3, 4], "position": ["CF", "CM", "CB", "CB"]}), {})
# The check's frame: home on the ball, 1 carrying it at 7 m/s away from 3, who stands 5 m behind
# him; 2 stands at (10, 10) and 4 sprints at him at 7 m/s from (2, 10).
PLAYERS = pd.DataFrame({"frame_id": 5, "period": 1, "player_id": [1, 2, 3, 4],
                        "team": ["home", "home", "away", "away"], "x": [0.0, 10.0, -5.0, 2.0],
                        "y": [0.0, 10.0, 0.0, 10.0], "vx": [7.0, 0.0, 0.0, 7.0], "vy": 0.0})


def _ctx(ball_now=(0.5, 0.0, 0.1), ball_before=(0.0, 0.0, 0.1), in_play=True) -> layers.Context:
    from trackviz.scene import Scene
    frames = pd.DataFrame({"frame_id": [4, 5], "period": 1, "clock_s": [0.4, 0.5],
                           "ball_x": [ball_before[0], ball_now[0]],
                           "ball_y": [ball_before[1], ball_now[1]],
                           "ball_z": [ball_before[2], ball_now[2]]}).set_index("frame_id",
                                                                             drop=False)
    events = pd.DataFrame({"event_type": ["player_possession"], "frame_start": [0],
                           "frame_end": [9], "player_id": [1]})
    phases = pd.DataFrame({"frame_start": [0 if in_play else 6], "frame_end": [9],
                           "team_in_possession_id": [10]})
    return Scene(MATCH, frames, PLAYERS, events, pd.DataFrame(), phases).at(5)


def _paper(r_p, v_p, r_t, v_t, react=0.7, vmax=12.0) -> float:
    """Eq. 1-3: presser p reaches where target t will be a second later."""
    r_p, v_p, r_t, v_t = (np.asarray(a, float) for a in (r_p, v_p, r_t, v_t))
    run = r_t + v_t - r_p
    cos = v_p @ run / (np.linalg.norm(v_p) * np.linalg.norm(run) + 1e-10)
    return (react + np.linalg.norm(r_t + v_t - (r_p + v_p * react)) / vmax
            + np.linalg.norm(v_p) * np.arccos(np.clip(cos, -1, 1)) / np.pi)


def _logistic(t, sigma=0.45, within=1.5) -> float:
    """Eq. 4."""
    return 1 / (1 + np.exp(-np.pi / np.sqrt(3) / sigma * (within - t)))


def test_each_chance_is_eq_1_to_4_with_the_defender_pressing():
    """3 stands still 12 m from where 1 will be in a second: 0.7 s to react and 12 m at 12 m/s.
    4 runs straight at 2, so no turn: from where 0.7 s at 7 m/s takes him, 3.1 m to go. Eq. 3's
    epsilon leaves that straight run's cosine a hair under 1, and its arccos 2e-6 rad, so the
    hand's no-turn value holds to 1e-5; Eq. 1-3 with the epsilon, `_paper`, holds to 1e-9."""
    c = pressing.chances(_ctx(), ball=False, speed_threshold=None)
    assert c.loc[3, 1] == pytest.approx(_logistic(0.7 + 12.0 / 12.0), abs=1e-9)
    assert c.loc[4, 2] == pytest.approx(_logistic(0.7 + 3.1 / 12.0), abs=1e-5)
    xy = PLAYERS.set_index("player_id")
    for d in (3, 4):
        for a in (1, 2):
            r_p, v_p = (xy.loc[d, ["x", "y"]], xy.loc[d, ["vx", "vy"]])
            hand = _logistic(_paper(r_p, v_p, xy.loc[a, ["x", "y"]], xy.loc[a, ["vx", "vy"]]))
            assert c.loc[d, a] == pytest.approx(hand, abs=1e-9)


def test_unravelsports_own_model_has_the_attackers_pressing():
    """The library's model, on the same frame without the ball, gives each defender's row the time
    the attacker needs to reach him: 2 reaches 4, a second on at (9, 10), in 0.7 s and 1 m."""
    import polars as pl
    from types import SimpleNamespace
    from unravel.soccer.models.pressing_intensity import PressingIntensity
    rows = [("1", "H", 0.0, 0.0, 7.0, True), ("2", "H", 10.0, 10.0, 0.0, False),
            ("3", "A", -5.0, 0.0, 0.0, False), ("4", "A", 2.0, 10.0, 7.0, False)]
    obj, team, x, y, vx, carrier = map(list, zip(*rows))
    n = len(rows)
    args = [pl.Series(x), pl.Series(y), pl.Series([0.0] * n), pl.Series(vx), pl.Series([0.0] * n),
            pl.Series([0.0] * n), pl.Series(np.abs(vx)), pl.Series(team), pl.Series(["H"] * n),
            pl.Series(obj), pl.Series(carrier)]
    pi = object.__new__(PressingIntensity)
    pi._method, pi._ball_method = "teams", "exclude"
    pi._orient, pi._line_method = "ball_owning", None
    pi._speed_threshold, pi._reaction_time, pi._sigma, pi._time_threshold = None, 0.7, 0.45, 1.5
    pi.settings = SimpleNamespace(max_player_speed=12.0, home_team_id="H")
    out = pi._PressingIntensity__compute(args)
    library = pd.DataFrame(out["probability_to_intercept"], index=out["rows"],
                           columns=out["columns"])
    ours = pressing.chances(_ctx(), ball=False, speed_threshold=None)
    assert library.loc["4", "2"] == pytest.approx(_logistic(0.7 + 1.0 / 12.0), abs=1e-9)
    assert ours.loc[4, 2] == pytest.approx(_logistic(0.7 + 3.1 / 12.0), abs=1e-5)
    assert abs(library.loc["4", "2"] - ours.loc[4, 2]) > 0.04


def test_the_ball_merges_into_the_carrier_as_the_larger_chance():
    """The ball steps 0.5 m in 0.1 s, so it moves at 5 m/s along x; a step past 28 m/s is a jump
    and leaves it out."""
    ctx = _ctx()
    merged = pressing.chances(ctx, speed_threshold=None)
    alone = pressing.chances(ctx, ball=False, speed_threshold=None)
    xy = PLAYERS.set_index("player_id")
    for d in (3, 4):
        ball = _logistic(_paper(list(xy.loc[d, ["x", "y"]]) + [0.0],
                                list(xy.loc[d, ["vx", "vy"]]) + [0.0], (0.5, 0.0, 0.1),
                                (5.0, 0.0, 0.0)))
        assert merged.loc[d, 1] == pytest.approx(max(alone.loc[d, 1], ball), abs=1e-9)
        assert merged.loc[d, 2] == pytest.approx(alone.loc[d, 2], abs=1e-12)
    jump = pressing.chances(_ctx(ball_before=(-5.0, 0.0, 0.1)), speed_threshold=None)
    pd.testing.assert_frame_equal(jump, alone)


def test_a_defender_under_the_active_pressing_speed_presses_no_one():
    c = pressing.chances(_ctx(), ball=False)
    assert (c.loc[3] == 0.0).all() and (c.loc[4] > 0.0).all()


def test_the_lanes_keep_the_floor_and_the_rings_the_pressure():
    ctx = _ctx()
    c = pressing.chances(ctx)
    lanes, rings = layers.run(layers.get("pressing_intensity", floor=0.2), ctx)
    assert (lanes.pairs["value"] >= 0.2).all() and lanes.style == "pressure"
    assert set(zip(lanes.pairs["from_id"], lanes.pairs["to_id"])) == {
        (d, a) for d in c.index for a in c.columns if c.loc[d, a] >= 0.2}
    hand = {a: 1 - np.prod(1 - c[a].to_numpy()) for a in c.columns}
    assert set(rings.values.index) == {a for a, p in hand.items() if p >= 0.2}
    for a in rings.values.index:
        assert rings.values[a] == pytest.approx(hand[a], abs=1e-12)
    (only, ring) = layers.run(layers.get("pressing_intensity", floor=0.0, targets="carrier"), ctx)
    assert set(only.pairs["to_id"]) == {1} and list(ring.values.index) == [1]


def test_nothing_is_drawn_while_the_ball_is_out_of_play():
    ctx = _ctx(in_play=False)
    lay = layers.get("pressing_intensity")
    (out,) = layers.run(lay, ctx)
    assert out.pairs.empty and lay.title(ctx) == "No pressing while the ball is out of play"


@requires_data
def test_on_a_real_frame_the_team_out_of_possession_presses():
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28183)
    lay = layers.get("pressing_intensity")
    lanes, rings = layers.run(lay, ctx)
    on = "home" if scene.in_possession(28183) == scene.match.team_ids["home"] else "away"
    team = ctx.players.set_index("player_id")["team"]
    assert (team[lanes.pairs["from_id"]] != on).all() and (team[lanes.pairs["to_id"]] == on).all()
    assert (lanes.pairs["value"] >= lay.floor).all()
    c = pressing.chances(ctx)
    second = 1 - np.exp(np.log1p(-c.fillna(0.0).clip(upper=1 - 1e-15)).sum(axis=0))
    assert set(rings.values.index) == set(second.index[second >= lay.floor])
    np.testing.assert_allclose(rings.values, second[rings.values.index], atol=1e-9)
