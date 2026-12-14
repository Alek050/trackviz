"""obso.py: the transition as Spearman's Eq. 6 writes it, the xG turned into the attack, OBSO the
product of its three fields on a real frame, the attackers in an offside position out of the
control, and the layer, which asks for its xG and says so without one."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, obso
from trackviz.io import Match

pytest.importorskip("databallpy")
X, Y = np.linspace(-52.5, 52.5, 106), np.linspace(-34.0, 34.0, 69)


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


def test_the_transition_is_a_normal_round_the_ball_weighed_by_control_summing_to_1():
    """With control everywhere, T falls off the ball as exp(-d² / 2σ²); where the team controls
    half as much, it weighs 0.5^α of that; it sums to 1, and to nothing with no control."""
    ball = (10.0, -5.0)
    full = obso.transition(X, Y, ball, np.ones((len(Y), len(X))))
    gx, gy = np.meshgrid(X, Y)
    d2 = (gx - ball[0]) ** 2 + (gy - ball[1]) ** 2
    assert full.sum() == pytest.approx(1.0)
    assert full / full.max() == pytest.approx(np.exp(-(d2 - d2.min()) / (2 * obso.SIGMA_M ** 2)))
    half = np.where(gx < 0, 0.5, 1.0)
    t = obso.transition(X, Y, ball, half)
    ratio = (t / full)[gx < 0].mean() / (t / full)[gx >= 0].mean()
    assert ratio == pytest.approx(0.5 ** obso.ALPHA) and t.sum() == pytest.approx(1.0)
    assert not obso.transition(X, Y, ball, np.zeros((len(Y), len(X)))).any()


def test_the_xg_is_read_in_the_attack_turned_half_a_turn_for_a_team_attacking_towards_minus_x():
    seen = []

    def towards(x, y, goal):
        seen.append(goal)
        return x + 1000 * y

    gx, gy = np.meshgrid(X, Y)
    assert obso.scoring(X, Y, towards, 52.5, 1.0) == pytest.approx(gx + 1000 * gy)
    assert obso.scoring(X, Y, towards, 52.5, -1.0) == pytest.approx(-gx - 1000 * gy)
    assert set(seen) == {52.5}


@requires_data
def test_on_a_real_frame_obso_is_its_three_fields_multiplied(scene):
    """On the pitch control's grid: T sums to 1, OBSO is S · C · T cell by cell, and an xG of 1
    leaves the chance of scoring the control the transition weighs."""
    ctx = scene.at(49465)
    one = obso.opportunity(ctx, lambda x, y, g: np.ones_like(x))
    assert one.obso.shape == (len(one.y), len(one.x)) == one.control.shape
    assert one.transition.sum() == pytest.approx(1.0)
    assert one.obso.sum() == pytest.approx((one.control * one.transition).sum())
    half = obso.opportunity(ctx, lambda x, y, g: np.full_like(x, 0.5))
    assert half.obso == pytest.approx(half.score * half.control * half.transition)
    assert half.obso.sum() == pytest.approx(0.5 * one.obso.sum())


@requires_data
def test_an_attacker_in_an_offside_position_is_out_of_the_control(scene):
    """On the first frame in play, within the first 3000, where the team on the ball has an
    attacker past the line, its control round him falls once he is left out, and he alone is."""
    for f in scene.frames.index[:3000]:
        if scene.in_possession(f) is None:
            continue
        ctx = scene.at(f)
        side = obso.attacking(ctx)
        out = obso.offside_ids(ctx, side)
        if out:
            break
    else:
        pytest.fail("no attacker in an offside position in the first 3000 frames")
    pid = next(iter(out))
    at = ctx.players.set_index("player_id").loc[pid, ["x", "y"]].to_numpy(float)
    x, y, kept = obso.control(ctx, side, offside=False)
    _, _, left_out = obso.control(ctx, side)
    i, j = np.argmin(np.abs(y - at[1])), np.argmin(np.abs(x - at[0]))
    assert left_out[i, j] < kept[i, j]
    assert out <= set(ctx.players.loc[ctx.players["team"] == side, "player_id"])


@requires_data
def test_the_layer_asks_for_an_xg_and_says_so(scene):
    ctx = scene.at(49465)
    bare = layers.get("obso")
    assert bare.title(ctx) == "No scoring chances without an xG: give the layer one"
    (none,) = layers.run(bare, ctx)
    assert not none.values.any() and none.style == "obso"
    value = lambda x, y, g: np.full_like(x, 0.3)  # noqa: E731
    layer = layers.get("obso", xg=value)
    assert layer.title(ctx) == "Scoring chances"
    (out,) = layers.run(layer, ctx)
    p = obso.opportunity(ctx, value)
    assert out.style == "obso" and out.values == pytest.approx(p.obso)
    assert out.vmax == pytest.approx(np.percentile(p.obso[p.obso > 0], 99))
    off = next(f for f in scene.frames.index if scene.in_possession(f) is None)
    assert layer.title(scene.at(off)) == "No scoring chances while the ball is out of play"
    assert not layers.run(layer, scene.at(off))[0].values.any()


def test_a_layer_is_refused_a_team_or_a_length_it_cannot_read():
    with pytest.raises(ValueError, match="team"):
        layers.get("obso", team="visitors")
    with pytest.raises(ValueError, match="metres"):
        layers.get("obso", sigma=0.0)
    match = Match(1, 105.0, 68.0, ("left_to_right",), {"home": 1, "away": 2}, pd.DataFrame(), {})
    ctx = layers.Context(match, pd.Series({"frame_id": 0}), pd.DataFrame())
    (out,) = layers.run(layers.get("obso"), ctx)
    assert out.values.shape == (69, 106) and not out.values.any()
