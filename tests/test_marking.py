"""marking.py: Franks et al.'s who's-guarding-whom model. The forward-backward pass equals the
exact sums over every sequence of states; a defender's spot is his attacker, the ball or the goal
at the weights' ends; stretches split at a missing frame and a change of players, leave the
keepers out and take the goal the defenders defend; a defender standing on one attacker's spot is
read as marking him, with the certainty the frame alone gives on a moved frame; the chance of
keeping a marking is per second; and on a real frame the lanes run from the team marking, each
defender's certainty summing to 1."""
import itertools

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, marking
from trackviz.io import Match

ROSTER = pd.DataFrame({"player_id": [1, 2, 3, 4, 8, 9], "jersey_number": [9, 10, 4, 5, 1, 13],
                       "position": ["CF", "AM", "CB", "CB", "GK", "GK"]})
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              ROSTER, {})
# home on the ball: 1 and 2 attack, 20 m apart; away marks: 3 and 4, and the keepers 8 and 9
ATTACKERS = {1: (20.0, -10.0), 2: (20.0, 10.0)}
BALL = (5.0, 0.0)


def _spot(attacker: int) -> np.ndarray:
    """Where a defender marking `attacker` stands, by hand, at the fit the layer draws with: the
    away side defends the right goal in the first half, since home attacks to the right."""
    gamma = marking.fitted()[0]
    return (gamma[0] * np.array(ATTACKERS[attacker]) + gamma[1] * np.array(BALL)
            + gamma[2] * np.array([52.5, 0.0]))


def _scene(frames=(0, 1, 2, 3, 4), kind="medium_block", swap_at=None):
    """3 stands on 1's spot and 4 on 2's on every frame; from `swap_at` on, 4 is replaced by 5."""
    from trackviz.scene import Scene
    rows = []
    for f in frames:
        sub = 5 if swap_at is not None and f >= swap_at else 4
        for pid, team, xy in ((1, "home", ATTACKERS[1]), (2, "home", ATTACKERS[2]),
                              (9, "home", (-50.0, 0.0)), (3, "away", _spot(1)),
                              (sub, "away", _spot(2)), (8, "away", (50.0, 0.0))):
            rows.append({"frame_id": f, "period": 1, "player_id": pid, "team": team,
                         "x": float(xy[0]), "y": float(xy[1])})
    players = pd.DataFrame(rows)
    fr = pd.DataFrame({"frame_id": list(frames), "period": 1,
                       "clock_s": [f / 10 for f in frames], "ball_x": BALL[0],
                       "ball_y": BALL[1]}).set_index("frame_id", drop=False)
    phases = pd.DataFrame({"frame_start": [0], "frame_end": [9], "team_in_possession_id": [10],
                           "team_out_of_possession_phase_type": [kind]})
    events = pd.DataFrame(columns=["event_type", "frame_start", "frame_end", "player_id"])
    roster = pd.concat([ROSTER, pd.DataFrame({"player_id": [5], "jersey_number": [6],
                                              "position": ["CB"]})], ignore_index=True)
    match = Match(1, 105.0, 68.0, MATCH.play_direction, MATCH.team_ids, roster, {})
    return Scene(match, fr, players, events, pd.DataFrame(), phases)


def test_forward_backward_equals_the_exact_sums_over_every_sequence():
    rng = np.random.default_rng(0)
    n, k, rho = 4, 3, 0.8
    log_e = rng.normal(0, 2, (n, 2, k))
    log_e[3, 1] = 0.0
    valid = np.ones((n, 2), bool)
    valid[3, 1] = False
    post, stays, ll = marking.forward_backward(log_e, rho, valid)
    for c, steps in ((0, 4), (1, 3)):
        p_state, stay, total = np.zeros((steps, k)), 0.0, 0.0
        for seq in itertools.product(range(k), repeat=steps):
            p = np.exp(log_e[0, c, seq[0]]) / k
            for t in range(1, steps):
                p *= (rho if seq[t] == seq[t - 1] else (1 - rho) / (k - 1))
                p *= np.exp(log_e[t, c, seq[t]])
            total += p
            stay += p * sum(seq[t] == seq[t - 1] for t in range(1, steps))
            for t in range(steps):
                p_state[t, seq[t]] += p
        np.testing.assert_allclose(post[:steps, c], p_state / total, atol=1e-12)
        assert stays[c] == pytest.approx(stay / total, abs=1e-12)
        assert ll[c] == pytest.approx(np.log(total), abs=1e-12)


def test_a_spot_at_the_weights_ends_is_the_attacker_the_ball_or_the_goal():
    o, ball, goal = np.array([[[3.0, 4.0]]]), np.array([[1.0, 2.0]]), np.array([50.0, 0.0])
    for gamma, want in (((1, 0, 0), o[0, 0]), ((0, 1, 0), ball[0]), ((0, 0, 1), goal)):
        np.testing.assert_allclose(marking.spots(o, ball, goal, gamma)[0, 0], want)


def test_stretches_split_at_a_gap_and_a_substitution_without_the_keepers():
    scene = _scene(frames=(0, 1, 2, 3, 4, 6, 7), swap_at=3)
    parts = marking.stretches(scene, 0, 9, "away", {8, 9})
    assert [list(s.frames) for s in parts] == [[0, 1, 2], [3, 4], [6, 7]]
    assert [list(s.defenders) for s in parts] == [[3, 4], [3, 5], [3, 5]]
    assert all(list(s.attackers) == [1, 2] for s in parts)
    np.testing.assert_allclose(parts[0].goal, [52.5, 0.0])
    np.testing.assert_allclose(marking.goal(scene, "home", 1), [-52.5, 0.0])
    np.testing.assert_allclose(marking.goal(scene, "away", 2), [-52.5, 0.0])


def test_a_defender_on_an_attacker_s_spot_is_read_as_marking_him():
    (out,) = layers.run(layers.get("marking"), _scene().at(2))
    best = out.pairs.loc[out.pairs.groupby("from_id")["strength"].idxmax()]
    assert dict(zip(best["from_id"], best["to_id"])) == {3: 1, 4: 2}
    assert (best["strength"] > 0.999).all() and out.style == "marking"
    assert set(out.pairs["Marker"]) <= {"4", "5"}


def test_a_moved_frame_takes_the_frame_alone():
    """On its own a frame gives 3 the attacker whose spot he stands on with the chance the two
    spots' gap leaves, exp(0) against exp(-gap^2 / 2 sigma^2), with no stretch around it."""
    scene = _scene()
    ctx = scene.at(2)
    moved = layers.Context(ctx.match, ctx.frame, ctx.players, ctx.events, frozenset({3}), scene)
    (out,) = layers.run(layers.get("marking", floor=0.0), moved)
    gap = np.linalg.norm(_spot(1) - _spot(2))
    want = 1 / (1 + np.exp(-gap ** 2 / (2 * marking.fitted()[1] ** 2)))
    got = out.pairs.set_index(["from_id", "to_id"])["strength"]
    assert got[(3, 1)] == pytest.approx(want, abs=1e-12) and out.provenance == "moved"


def test_the_chance_of_keeping_a_marking_is_per_second():
    lay = layers.get("marking")
    s = marking.stretches(_scene(), 0, 9, "away", {8, 9})[0]
    assert lay._rho(_scene().at(0), s) == pytest.approx(marking.fitted()[2], rel=1e-12)
    with pytest.raises(ValueError, match="sum to 1"):
        layers.get("marking", gamma=(0.5, 0.5, 0.5))


def test_nothing_is_drawn_outside_an_organised_defence_unless_asked():
    ctx = _scene(kind="defending_transition").at(2)
    lay = layers.get("marking")
    (out,) = layers.run(lay, ctx)
    assert out.pairs.empty and lay.title(ctx) == "No marking outside an organised defence"
    (every,) = layers.run(layers.get("marking", phases=None), ctx)
    assert not every.pairs.empty


@requires_data
def test_on_a_real_frame_the_team_marking_draws_its_certainty():
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28183)
    (out,) = layers.run(layers.get("marking", floor=0.0), ctx)
    team = ctx.players.set_index("player_id")["team"]
    on = "home" if scene.in_possession(28183) == scene.match.team_ids["home"] else "away"
    assert (team[out.pairs["from_id"]] != on).all() and (team[out.pairs["to_id"]] == on).all()
    np.testing.assert_allclose(out.pairs.groupby("from_id")["strength"].sum(), 1.0, atol=1e-9)
    lay = layers.get("marking")
    (drawn,) = layers.run(lay, ctx)
    assert (drawn.pairs["strength"] >= lay.floor).all()
