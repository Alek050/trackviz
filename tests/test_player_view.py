"""player_view.py: the player's view in 2D. On a match without pose the head follows the run and a
player who has not moved faces the ball; the field is Bekkers' model as `trackviz.vision`
computes it for that head, the edges end on the pitch's line, dashed as estimated; the view is
the asked player's, else the carrier's, else the one nearest the ball, and the title says which; a
head measured on two pose frames is read halfway round the circle, through the wrap at 180
degrees; what the others hide is the field's shade; and on the real data a pose match's head is
measured and another match's estimated."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, player_view, vision
from trackviz.io import Match

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2, 3], "jersey_number": [9, 4, 5],
                            "short_name": ["A", "B", "C"], "position": ["CF", "CB", "CB"]}), {})


def _scene(carrier=1, ball=(0.3, 0.0)):
    """1 runs along +x at 5 m/s through frames 0 to 5; 2 stands 10 m ahead of him and 3 10 m
    behind."""
    from trackviz.scene import Scene
    rows = []
    for f in range(6):
        for pid, team, x, vx in ((1, "home", -2.5 + 0.5 * f, 5.0), (2, "away", 10.0, 0.0),
                                 (3, "away", -10.0, 0.0)):
            rows.append({"frame_id": f, "period": 1, "player_id": pid, "team": team, "x": x,
                         "y": 0.0, "vx": vx, "vy": 0.0})
    frames = pd.DataFrame({"frame_id": range(6), "period": 1, "clock_s": np.arange(6) / 10,
                           "ball_x": ball[0], "ball_y": ball[1]}).set_index("frame_id",
                                                                            drop=False)
    events = (pd.DataFrame({"event_type": ["player_possession"], "frame_start": [0],
                            "frame_end": [9], "player_id": [carrier]}) if carrier else
              pd.DataFrame(columns=["event_type", "frame_start", "frame_end", "player_id"]))
    return Scene(MATCH, frames, pd.DataFrame(rows), events, pd.DataFrame())


def test_the_field_is_bekkers_model_for_a_head_that_follows_the_run():
    """2 and 3 have not moved, so each faces the ball: 2 turned back towards it, 3 forward."""
    ctx = _scene().at(5)
    field, edge, ring = layers.run(layers.get("vision"), ctx)
    model = vision.Vision(0.0, 0.0, 0.0, 5.0, (105.0, 68.0),
                          cells_per_metre=player_view.CELLS_PER_METRE)
    want = model.compute(np.array([10.0, -10.0]), np.zeros(2), np.array([np.pi, 0.0]))
    np.testing.assert_allclose(np.nan_to_num(field.values), want, atol=1e-12)
    assert (np.isnan(field.values) == (model.field_of_view() == 0)).all()
    np.testing.assert_allclose(field.x, model.gx[0])
    assert field.style == "vision" and field.floor == player_view.FLOOR
    assert edge.provenance == "estimated" and edge.heading == "Field of view"
    assert {m.text for m in edge.marks} == {"Head direction, estimated from the run"}
    ends = sorted(float(m.xy[-1, 1]) for m in edge.marks)
    assert ends == pytest.approx([-34.0, 34.0], abs=1e-9)
    assert ring.values.to_dict() == {1: True}


def test_what_the_others_hide_is_the_fields_shade_and_its_look_is_a_keyword():
    """The shade is the share of his view the others take, against the most the model lets a
    player hide: the field is the open field of view less that share, the shade lies behind 2,
    the one player ahead of him, and nowhere short of him. It is cut out of the field by
    default, or drawn in a meaning's colour or one's own; `shade=False` and a field with no
    occlusion carry none, and `floor` and `cells` are the layer's to set."""
    ctx = _scene().at(5)
    field = layers.run(layers.get("vision"), ctx)[0]
    open_ = layers.run(layers.get("vision", occlusion=False), ctx)[0]
    left = 1 - vision.MAX_OCCLUSION_ALPHA * field.shade
    np.testing.assert_allclose(np.nan_to_num(field.values), np.nan_to_num(open_.values) * left,
                               atol=1e-12)
    gx, gy = np.meshgrid(field.x, field.y)
    behind = field.shade[(gx > 11) & (np.abs(gy) < 0.2)]
    # behind him the shade runs from 0.40 to 0.96 on this scene
    assert behind.min() > 0.3 and behind.max() <= 1 and field.shade[gx < 9].max() == 0
    assert (field.shade_style, field.shaded) == ("cut", player_view.HIDDEN)
    assert open_.shade is None and not open_.shaded
    assert layers.run(layers.get("vision", shade=False), ctx)[0].shade is None
    for look in ("danger", "neutral", "#ff8800"):
        assert layers.run(layers.get("vision", shade=look), ctx)[0].shade_style == look
    assert layers.run(layers.get("vision", floor=0.0), ctx)[0].floor == 0
    coarse = layers.run(layers.get("vision", cells=vision.CELLS_PER_METRE), ctx)[0]
    assert coarse.values.shape == (204, 315) and field.values.shape == (680, 1050)
    with pytest.raises(ValueError, match="cells"):
        layers.get("vision", cells=0)
    with pytest.raises(ValueError, match="shade"):
        layers.get("vision", shade="stripes")


def test_without_its_field_the_view_is_its_cone_and_ring_and_inputs_are_what_the_model_reads():
    """A second player's view beside a first's: no Surface, the edges a full view draws, and an
    empty Marks when the edges and the ring are off too. `inputs` gives the head, whether the
    pose measured it, the speed and the facing the field is computed from."""
    ctx = _scene().at(5)
    edge, ring = layers.run(layers.get("vision", field=False), ctx)
    full = layers.run(layers.get("vision"), ctx)
    assert isinstance(edge, layers.Marks) and isinstance(ring, layers.PerPlayer)
    assert [m.xy.tolist() for m in edge.marks] == [m.xy.tolist() for m in full[1].marks]
    (empty,) = layers.run(layers.get("vision", field=False, edges=False, ring=False), ctx)
    assert isinstance(empty, layers.Marks) and not empty.marks
    head, seen, speed, facing = player_view.inputs(ctx, 1)
    assert (head, seen, speed) == (0.0, False, 5.0) and np.allclose(facing, [0.0, np.pi, 0.0])


def test_the_view_is_the_asked_player_s_else_the_carrier_s_else_the_nearest_to_the_ball():
    loose = _scene(carrier=None, ball=(9.0, 0.0)).at(5)
    assert player_view.observer(_scene().at(5), None) == 1
    assert player_view.observer(loose, None) == 2
    assert player_view.observer(_scene().at(5), 3) == 3
    assert layers.get("vision").title(_scene().at(5)) == "What the player on the ball can see"
    assert layers.get("vision").title(loose) == "What the player nearest the ball can see"
    assert layers.get("vision", player=3).title(_scene().at(5)) == "What one player can see"
    lay = layers.get("vision", player=99)
    ctx = _scene().at(5)
    (out,) = layers.run(lay, ctx)
    assert not out.marks and lay.title(ctx) == "No player to see from at this frame"


def test_a_measured_head_is_read_halfway_round_the_circle(monkeypatch):
    """Frame 5 falls between pose frames 12 and 13: a head at 170 degrees on one and -170 on the
    other is at 180 between them, where averaging the numbers would face it the other way."""
    idx = pd.MultiIndex.from_product([[12, 13], [1, 2, 3]], names=["pose_frame_id", "player_id"])
    table = pd.DataFrame({"head_angle": np.radians([170.0, 0, 0, -170.0, 0, 0]),
                          "shoulder_angle": 0.0}, index=idx)
    monkeypatch.setattr(player_view, "measured", lambda match_id: table)
    ctx = _scene().at(5)
    head = player_view.from_pose(ctx, "head_angle")
    assert abs(np.cos(head[1]) + 1) < 1e-12
    _, edge, _ = layers.run(layers.get("vision"), ctx)
    assert edge.provenance == "measured"
    assert {m.text for m in edge.marks} == {"Head direction, measured"}


@requires_data
def test_a_pose_match_measures_the_head_and_another_estimates_it():
    from trackviz.scene import Scene
    ctx = Scene.load(1996435).at(28184)
    field, edge, _ = layers.run(layers.get("vision"), ctx)
    me = player_view.observer(ctx, None)
    head = player_view.measured(1996435).loc[(70460, me), "head_angle"]
    p = ctx.players
    others = p["player_id"] != me
    run = player_view.from_run(ctx)
    facing = player_view.from_pose(ctx, "shoulder_angle").fillna(run)[others.to_numpy()]
    vx, vy = (p.set_index("player_id").loc[me, c] for c in ("vx_causal", "vy_causal"))
    if not np.isfinite(vx):
        vx, vy = (p.set_index("player_id").loc[me, c] for c in ("vx", "vy"))
    me_xy = p.set_index("player_id").loc[me, ["x", "y"]].to_numpy(float)
    want = vision.Vision(*me_xy, head, float(np.hypot(vx, vy)),
                         (ctx.match.pitch_length, ctx.match.pitch_width),
                         cells_per_metre=player_view.CELLS_PER_METRE).compute(
        p.loc[others, "x"].to_numpy(float), p.loc[others, "y"].to_numpy(float),
        facing.to_numpy())
    np.testing.assert_allclose(np.nan_to_num(field.values), want, atol=1e-12)
    assert edge.provenance == "measured"
    other = Scene.load(2015213)
    (_, edge, _) = layers.run(layers.get("vision"), other.at(9320))
    assert edge.provenance == "estimated"
