"""accessible_space.py: the adapter against the library it wraps, on a real frame. With the
library's own value field, the areas are get_dangerous_accessible_space's and the cover shadows
get_das_covered's; the completion of a pass is a probability for every target; the polar field is
read onto the pitch's cells as written, checked on a field whose value is known everywhere; and
both layers serve from the registry with their titles, in the colours of what they mean, the
dangerous field with its top and the shadows with both their columns, nothing drawn while the ball
is out of play."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import accessible_space as A
from trackviz import events, layers
from trackviz.io import Match

pytest.importorskip("accessible_space")


@pytest.fixture(scope="module")
def ctx():
    """A frame of 1996435 inside a phase with a player on the ball."""
    from trackviz.scene import Scene
    s = Scene.load(1996435)
    f = next(f for f in range(28000, 30000) if f in s.frames.index and s.in_possession(f)
             is not None and events.carrier(events.active(s.events, f)) is not None)
    return s.at(f)


def _library_value():
    """The library's own value of a spot, as an xG the layers take (`accessible_space.Value`)."""
    from accessible_space.interface import _get_danger
    from accessible_space.utility import _dist_to_opp_goal, _opening_angle_to_goal
    return lambda x, y, goal: _get_danger(_dist_to_opp_goal(x, y, goal),
                                          _opening_angle_to_goal(x, y))


@requires_data
def test_with_the_librarys_own_value_the_areas_are_the_librarys(ctx):
    from accessible_space import get_dangerous_accessible_space
    side = A.attacking(ctx)
    ours = A.space(ctx, n_angles=30, value=_library_value())
    ret = get_dangerous_accessible_space(A.frame(ctx, side), **A._library_kw(30), **A.box(ctx))
    assert ours.accessible == pytest.approx(ret.acc_space.iloc[0], rel=1e-9)
    assert ours.dangerous == pytest.approx(ret.das.iloc[0], rel=1e-9)


@requires_data
def test_with_the_librarys_own_value_the_cover_shadows_are_get_das_covereds(ctx):
    from accessible_space import get_das_covered
    side = A.attacking(ctx)
    t = A.frame(ctx, side)
    ref = get_das_covered(t, **A._library_kw(30), **A.box(ctx)).cover_shadow_das.dropna()
    ref.index = t.loc[ref.index, "player_id"].to_numpy()
    ours = A.cover(ctx, n_angles=30, value=_library_value())
    assert len(ours) == 11
    assert ours.sort_index().to_numpy() == pytest.approx(ref.sort_index().to_numpy(), abs=1e-6)


@requires_data
def test_the_completion_of_a_pass_is_a_probability_for_every_target(ctx):
    side = A.attacking(ctx)
    mates = ctx.players[ctx.players["team"] == side][["x", "y"]].to_numpy(float)
    xc = A.completion(ctx, mates)
    assert xc.shape == (len(mates),) and np.all((xc >= 0) & (xc <= 1)) and np.isfinite(xc).all()


def test_the_polar_field_is_read_onto_the_cells_linearly_along_and_across_the_rays():
    """A field equal to the distance from the ball reads back as that distance on every cell in
    range, whatever the ray, and 0 past the last step; one equal to the ray's index reads the
    angle's share between two rays."""
    n, r = 8, np.arange(0.0, 31.0, 3.0)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)[None]
    ball = (10.0, -5.0)
    sim = SimpleNamespace(phi_grid=phi, r_grid=r,
                          x_grid=ball[0] + np.cos(phi)[..., None] * r,
                          y_grid=ball[1] + np.sin(phi)[..., None] * r)
    match = Match(1, 105.0, 68.0, ("left_to_right",), {"home": 1, "away": 2}, pd.DataFrame(), {})
    c = layers.Context(match, pd.Series({"frame_id": 0}), pd.DataFrame())
    radial = A.Space(sim, np.tile(r, (n, 1)), np.ones((n, len(r))), 0.0, 0.0)
    x, y, v = A.grid(radial, c, cell_m=1.0)
    gx, gy = np.meshgrid(x, y)
    d = np.hypot(gx - ball[0], gy - ball[1])
    assert v[d <= r[-1]] == pytest.approx(d[d <= r[-1]], abs=1e-9)
    assert np.all(v[d > r[-1]] == 0)
    rays = A.Space(sim, np.tile(np.arange(n, dtype=float)[:, None], (1, len(r))),
                   np.ones((n, len(r))), 0.0, 0.0)
    _, _, w = A.grid(rays, c, cell_m=1.0)
    turn = (np.arctan2(gy - ball[1], gx - ball[0]) % (2 * np.pi)) / (2 * np.pi) * n
    inside = (d <= r[-1]) & (turn < n - 1)
    assert w[inside] == pytest.approx(turn[inside], abs=1e-9)


@requires_data
def test_both_layers_serve_from_the_registry_with_their_titles(ctx):
    """The space in the colour of what is safe, a share drawn at full strength at 1; the
    dangerous space in the colour of danger, at full strength at the 99th percentile of its
    values above 0; the shadows a number per defender, both of them offered for the table, the
    one ringed first."""
    field = layers.get("accessible_space")
    (out,) = layers.run(field, ctx)
    assert isinstance(out, layers.Surface) and out.values.shape == (len(out.y), len(out.x))
    assert 0 <= out.values.min() and out.values.max() <= 1 and out.values.max() > 0.5
    assert (out.style, out.vmax) == ("space", None)
    assert field.title(ctx) == "Space within reach"
    danger = layers.get("accessible_space", dangerous=True)
    (d,) = layers.run(danger, ctx)
    assert np.all(d.values <= out.values + 1e-12) and d.style == "dangerous_space"
    assert d.vmax == pytest.approx(np.percentile(d.values[d.values > 0], 99))
    (shadows,) = layers.run(layers.get("cover_shadow"), ctx)
    side = A.attacking(ctx)
    defenders = set(ctx.players.loc[ctx.players["team"] != side, "player_id"])
    assert set(shadows.values.index) == defenders and shadows.style == "cover"
    assert list(shadows.table) == ["Dangerous m²", "Total m²"]
    assert shadows.values.to_numpy() == pytest.approx(shadows.cells["Dangerous m²"].to_numpy())
    (total,) = layers.run(layers.get("cover_shadow", dangerous=False), ctx)
    assert list(total.table) == ["Total m²", "Dangerous m²"]
    assert total.values.to_numpy() == pytest.approx(shadows.cells["Total m²"].to_numpy())


@requires_data
def test_cover_reads_one_of_the_two_shadows_covers_gives(ctx):
    both = A.covers(ctx, n_angles=30)
    assert list(both.columns) == ["accessible", "dangerous"]
    assert A.cover(ctx, n_angles=30).to_numpy() == pytest.approx(both["dangerous"].to_numpy())
    assert A.cover(ctx, n_angles=30, dangerous=False).to_numpy() == pytest.approx(
        both["accessible"].to_numpy())


@requires_data
def test_any_xg_given_weighs_the_space_in_place_of_the_packages(ctx):
    """An xG of 1 at every spot leaves the dangerous field the accessible one and one of 0 empties
    it and every shadow; each is called with that pitch's goal line."""
    goals = []

    def one(x, y, goal):
        goals.append(goal)
        return np.ones_like(x)

    def zero(x, y, goal):
        return np.zeros_like(x)

    (plain,) = layers.run(layers.get("accessible_space", n_angles=30), ctx)
    (full,) = layers.run(layers.get("accessible_space", dangerous=True, n_angles=30, xg=one), ctx)
    (none,) = layers.run(layers.get("accessible_space", dangerous=True, n_angles=30, xg=zero),
                         ctx)
    assert full.values == pytest.approx(plain.values) and not none.values.any()
    assert goals and set(goals) == {ctx.match.pitch_length / 2}
    (shadows,) = layers.run(layers.get("cover_shadow", n_angles=30, xg=zero), ctx)
    assert (shadows.values == 0).all()


@requires_data
def test_nothing_is_read_while_the_ball_is_out_of_play():
    from trackviz.scene import Scene
    s = Scene.load(1996435)
    f = next(f for f in s.frames.index if s.in_possession(f) is None)
    c = s.at(f)
    field = layers.get("accessible_space")
    assert field.title(c) == "No space within reach while the ball is out of play"
    (out,) = layers.run(field, c)
    assert not out.values.any()
    assert layers.run(layers.get("cover_shadow"), c)[0].values.empty


def test_a_weighed_fields_top_is_the_99th_percentile_of_what_is_above_0():
    v = np.r_[np.zeros(50), -1.0, np.nan, np.arange(1.0, 101.0)]
    assert A.top(v) == pytest.approx(np.percentile(np.arange(1.0, 101.0), 99))
    assert A.top(np.zeros(4)) is None


def test_a_frame_built_by_hand_names_its_team():
    match = Match(1, 105.0, 68.0, ("left_to_right",), {"home": 1, "away": 2}, pd.DataFrame(), {})
    c = layers.Context(match, pd.Series({"frame_id": 0, "period": 1}), pd.DataFrame())
    with pytest.raises(ValueError, match="name the team"):
        A.attacking(c)
    assert A.attacking(c, "away") == "away"
    with pytest.raises(ValueError, match="team is"):
        A.attacking(c, "visitors")
