"""pitch_control.py: databallpy's pitch control read the right way round, each of its three
departures from Fernández & Bornn 2018 pinned against numbers worked out from the paper's formulas,
the causal velocities a model reads with the centred one standing in where they are missing, and
the layer on a real frame."""
import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

pc = pytest.importorskip("databallpy.features.pitch_control")
calculate_scaling_matrix = pc.calculate_scaling_matrix
get_pitch_control_single_frame = pc.get_pitch_control_single_frame
get_player_influence = pc.get_player_influence

from trackviz import layers, pitch_control  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.pitch_control import PitchControl  # noqa: E402

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})


def _ctx(rows, ball=(0.0, 0.0), moved=frozenset()) -> layers.Context:
    """Players as (player_id, team, x, y, vx, vy), their causal velocities the same."""
    p = pd.DataFrame(rows, columns=["player_id", "team", "x", "y", "vx", "vy"])
    p = p.assign(frame_id=0, vx_causal=p["vx"], vy_causal=p["vy"])
    frame = pd.Series({"frame_id": 0, "period": 1, "ball_x": ball[0], "ball_y": ball[1]})
    return layers.Context(MATCH, frame, p, moved=moved)


def _cell(out: layers.Surface, x: float, y: float) -> float:
    return float(out.values[np.abs(out.y - y).argmin(), np.abs(out.x - x).argmin()])


def test_a_home_player_alone_by_a_spot_controls_it_for_home():
    """databallpy returns sigmoid(away - home), the away team's control, though its docstring
    says the home team's; the layer turns it round, so a lone home player's spot reads home."""
    ctx = _ctx([(1, "home", 10.0, 5.0, 0.0, 0.0), (2, "away", -40.0, -20.0, 0.0, 0.0)])
    (out,) = layers.run(PitchControl(), ctx)
    raw = get_pitch_control_single_frame(pitch_control.frame(ctx), [105.0, 68.0], n_x_bins=106,
                                         n_y_bins=69)
    assert _cell(out, 10.0, 5.0) > 0.5 and _cell(out, -40.0, -20.0) < 0.5
    assert raw[np.abs(out.y - 5.0).argmin(), np.abs(out.x - 10.0).argmin()] < 0.5
    assert np.allclose(out.values, 1.0 - raw)
    assert out.diverging and out.teams == ("away", "home") and out.style == "kit"


def test_databallpy_normalises_each_influence_by_its_maximum_over_the_grid():
    """A player at the origin running at 6 m/s along x, 30 m from the ball: R = 10 (Fig. 9),
    Srat = 36 / 169 (Eq. 18), and databallpy's spread along x 10 (1 + 36/169) = 12.130178 m. Its
    influence is 1 at the mean, 3 m ahead (Eq. 21), and exp(-4.5 / 12.130178^2) = 0.969880 at the
    player. The paper's Eq. 13 divides by the density at the player instead: 1 there, and with its
    1/2 in Eq. 19, exp(4.5 / 6.065089^2) = 1.130129 at the mean."""
    grid = np.meshgrid(np.arange(-20.0, 20.5, 0.5), np.arange(-10.0, 10.5, 0.5))
    influence = get_player_influence(0.0, 0.0, 6.0, 0.0, 30.0, grid)
    at = {(x, y): influence[np.isclose(grid[1], y) & np.isclose(grid[0], x)][0]
          for x, y in ((0.0, 0.0), (3.0, 0.0))}
    assert at[(0.0, 0.0)] == pytest.approx(0.969880, abs=1e-6)
    assert at[(3.0, 0.0)] == pytest.approx(1.0) and influence.max() == pytest.approx(1.0)


def test_databallpy_leaves_out_the_papers_half_in_its_scale():
    """A player standing still 30 m from the ball: R = min(4 + 30^3 / 972, 10) = 10 and Srat = 0,
    so the paper's Eq. 19 scales by (10 + 0) / 2 = 5 along both axes; databallpy by 10."""
    assert np.allclose(calculate_scaling_matrix(0.0, 30.0), [[10.0, 0.0], [0.0, 10.0]])


def test_the_causal_velocity_is_read_and_the_centred_one_stands_in_where_it_is_missing():
    """databallpy leaves out a player without a velocity; the layer keeps him with the centred
    one, and `causal=False` reads the centred ones throughout."""
    ctx = _ctx([(1, "home", 0.0, 0.0, 3.0, 0.0), (2, "away", 20.0, 0.0, 1.0, 1.0)])
    ctx.players.loc[ctx.players.player_id == 2, "vx_causal"] = np.nan
    ctx.players.loc[ctx.players.player_id == 1, "vx_causal"] = 2.0
    f = pitch_control.frame(ctx)
    assert f["home_1_vx"] == 2.0 and f["away_2_vx"] == 1.0
    assert pitch_control.frame(ctx, causal=False)["home_1_vx"] == 3.0


def test_it_says_what_it_lacks():
    ctx = _ctx([(1, "home", 0.0, 0.0, 0.0, 0.0)])
    with pytest.raises(ValueError, match="velocities"):
        pitch_control.frame(layers.Context(MATCH, ctx.frame, ctx.players.drop(columns=["vx"])))
    with pytest.raises(ValueError, match="ball"):
        pitch_control.frame(_ctx([(1, "home", 0.0, 0.0, 0.0, 0.0)], ball=(np.nan, 0.0)))
    with pytest.raises(ValueError, match="metres"):
        PitchControl(cell_m=0)


def test_it_is_found_by_name_has_its_title_and_recomputes_on_a_moved_frame():
    ctx = _ctx([(1, "home", 0.0, 0.0, 0.0, 0.0), (2, "away", 9.0, 0.0, 0.0, 0.0)],
               moved=frozenset({1}))
    assert isinstance(layers.get("pitch_control", cell_m=2.0), PitchControl)
    assert PitchControl().title(ctx) == "Space each team controls"
    (out,) = layers.run(layers.get("pitch_control"), ctx)
    assert out.provenance == "moved"


@requires_data
def test_a_real_frame_is_the_pitch_in_one_metre_cells_from_touchline_to_touchline():
    """At 28183 of 1996435: cells from goal line to goal line and touchline to touchline, both
    included, every value inside (0, 1), and the causal velocities give another surface than the
    centred ones."""
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28183)
    (out,) = layers.run(layers.get("pitch_control"), ctx)
    length, width = scene.match.pitch_length, scene.match.pitch_width
    assert out.x[0] == -length / 2 and out.x[-1] == length / 2 and np.allclose(np.diff(out.x), 1)
    assert out.y[0] == -width / 2 and out.y[-1] == width / 2 and np.allclose(np.diff(out.y), 1)
    assert 0 < out.values.min() and out.values.max() < 1
    (centred,) = layers.run(layers.get("pitch_control", causal=False), ctx)
    assert np.abs(out.values - centred.values).max() > 1e-3
