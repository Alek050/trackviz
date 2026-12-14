"""player_view.OptionsInView: how well the passer sees each passing option's region, Arbués-Sangüesa
et al. 2020's disc round the receiver joined to a tube from the passer, his field's mean over it.
The region is that disc and that tube inside the pitch, its lattice's area near the exact one; an
option ahead of a passer looking along his run is in view and one behind him is not; without what
the others hide no option is seen less; the passer is the carrier, else whoever had the ball when
the latest option began; an estimated head draws nothing unless asked, and then dashed; and on
the real data the share of one option matches a hand computation."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, player_view, vision
from trackviz.io import Match

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2, 3, 4], "jersey_number": [9, 4, 5, 6],
                            "short_name": ["A", "B", "C", "D"],
                            "position": ["CF", "CB", "CB", "CB"]}), {})


def _scene(carrier=1):
    """1 runs along +x at 5 m/s through frames 0 to 5 and is at the centre spot on frame 5; his
    team-mates 2 and 3 stand 15 m ahead of him and 15 m behind, each a live option of his, and
    4, an opponent, stands to one side."""
    from trackviz.scene import Scene
    rows = []
    for f in range(6):
        for pid, team, x, y, vx in ((1, "home", -2.5 + 0.5 * f, 0.0, 5.0),
                                    (2, "home", 15.0, 0.0, 0.0), (3, "home", -15.0, 0.0, 0.0),
                                    (4, "away", 5.0, 20.0, 0.0)):
            rows.append({"frame_id": f, "period": 1, "player_id": pid, "team": team, "x": x,
                         "y": y, "vx": vx, "vy": 0.0})
    frames = pd.DataFrame({"frame_id": range(6), "period": 1, "clock_s": np.arange(6) / 10,
                           "ball_x": 0.3, "ball_y": 0.0}).set_index("frame_id", drop=False)
    events = pd.DataFrame({
        "event_type": ["player_possession", "passing_option", "passing_option"],
        "frame_start": [0, 1, 2], "frame_end": [9, 9, 9], "player_id": [carrier, 2, 3],
        "player_in_possession_id": [np.nan, 1, 1]})
    if carrier is None:
        events = events.iloc[1:]
    return Scene(MATCH, frames, pd.DataFrame(rows), events, pd.DataFrame())


def test_the_region_is_the_disc_joined_to_the_tube_inside_the_pitch():
    """A 20 m pass along the halfway line: every point lies in the 5 m disc round the receiver
    or in the 2 m tube from the passer, and their union's exact area, 25 pi + 40 - sqrt(24) - 25
    asin(0.2), is what the lattice covers, each point counting its own square: 3.9% over it at
    the layer's 0.25 m, the points on the edges counted whole, and 1.9% at 0.125 m. Near a
    touchline the disc is cut at the line."""
    pts = player_view.region((0.0, 0.0), (20.0, 0.0), (105.0, 68.0))
    disc = np.hypot(pts[:, 0] - 20, pts[:, 1]) <= player_view.DISC_M + 1e-9
    tube = (pts[:, 0] >= -1e-9) & (pts[:, 0] <= 20 + 1e-9) & (np.abs(pts[:, 1]) <= 1 + 1e-9)
    assert (disc | tube).all()
    exact = 25 * np.pi + 40 - np.sqrt(24) - 25 * np.arcsin(0.2)
    over = len(pts) * player_view.STEP_M ** 2 / exact - 1
    finer = len(player_view.region((0.0, 0.0), (20.0, 0.0), (105.0, 68.0), 0.125)) / 64 / exact
    assert 0 < finer - 1 < over < 0.05
    edge = player_view.region((0.0, 30.0), (10.0, 33.0), (105.0, 68.0))
    assert np.abs(edge[:, 1]).max() <= 34.0 and len(edge)


def test_the_passer_is_the_carrier_else_who_had_the_ball_when_the_latest_option_began():
    from trackviz import passing_options
    ctx = _scene().at(5)
    assert player_view.passer(ctx, passing_options.live(ctx)) == 1
    loose = _scene(carrier=None).at(5)
    assert player_view.passer(loose, passing_options.live(loose)) == 1
    assert player_view.passer(ctx, passing_options.live(ctx).iloc[:0]) is None


def test_an_estimated_head_draws_nothing_unless_asked_and_then_dashed():
    """No match here has pose, so the head is the run's: the layer draws nothing by default and
    its title says why; asked, it is the same model, a ring per option, dashed."""
    ctx = _scene().at(5)
    lay = layers.get("options_in_view")
    (out,) = layers.run(lay, ctx)
    assert isinstance(out, layers.Marks) and not out.marks
    assert lay.title(ctx) == "No measured head to see the options from"
    asked = layers.get("options_in_view", estimated=True)
    (rings,) = layers.run(asked, ctx)
    assert isinstance(rings, layers.PerPlayer) and rings.provenance == "estimated"
    assert rings.heading == "Passing options in view, head estimated from the run"
    assert rings.style == "vision" and rings.vmax == 1.0
    assert rings.table == {player_view.IN_VIEW: ".0%"}
    assert rings.cells[player_view.IN_VIEW].to_dict() == rings.values.to_dict()
    assert asked.title(ctx) == "Passing options in view"
    with pytest.raises(ValueError, match="step"):
        layers.get("options_in_view", step=0)


def test_ahead_along_his_run_is_in_view_behind_him_is_not_and_nobody_hides_more_than_all():
    """1 looks along his run: 2, ahead, takes the mean `Vision.at` gives his region, read here on
    its own points with the others facing the ball, as players who have not moved do; 3, behind,
    lies outside the 120-degree wedge but for the passer's own point; and with what the others
    hide left out no value falls."""
    ctx = _scene().at(5)
    (rings,) = layers.run(layers.get("options_in_view", estimated=True), ctx)
    (open_,) = layers.run(layers.get("options_in_view", estimated=True, occlusion=False), ctx)
    v = vision.Vision(0.0, 0.0, 0.0, 5.0, (105.0, 68.0))
    pts = player_view.region((0.0, 0.0), (15.0, 0.0), (105.0, 68.0))
    want = v.at(pts[:, 0], pts[:, 1], np.array([15.0, -15.0, 5.0]), np.array([0.0, 0.0, 20.0]),
                np.arctan2([0.0, 0.0, -20.0], [-14.7, 15.3, -4.7])).mean()
    assert rings.values[2] == pytest.approx(want, abs=1e-12)
    # on this scene 2 takes 0.873 and 3 0.0006, the passer's own point of the lattice
    assert rings.values[2] > 0.8 and rings.values[3] < 0.01
    assert (open_.values >= rings.values - 1e-12).all()


@requires_data
def test_on_a_pose_match_each_share_matches_a_hand_computation():
    """1996435, frame 28168: Hollman, the 6 of Sydney, on the ball before the pass to Lolley that
    leads to the second goal, his head measured. Each option's share against the same model read
    on a region built here, the disc and the tube on a lattice of 0.1 m: the three differ by
    0.0004, 0.0014 and 0.0007."""
    from trackviz import passing_options
    from trackviz.scene import Scene
    ctx = Scene.load(1996435).at(28168)
    (rings,) = layers.run(layers.get("options_in_view"), ctx)
    me = player_view.passer(ctx, passing_options.live(ctx))
    head, seen, speed, facing = player_view.inputs(ctx, me)
    assert seen and rings.provenance == "derived" and len(rings.values) == 3
    assert rings.heading == "Passing options in view"
    p = ctx.players
    ids, xy = p["player_id"].to_numpy(), p[["x", "y"]].to_numpy(float)
    length, width = ctx.match.pitch_length, ctx.match.pitch_width
    a = xy[ids == me][0]
    v = vision.Vision(*a, head, speed, (length, width))
    grid = np.mgrid[-60:60:0.1, -40:40:0.1].reshape(2, -1).T
    for receiver, share in rings.values.items():
        b = xy[ids == receiver][0]
        d = b - a
        along = (grid - a) @ d / (d @ d)
        tube = (along >= 0) & (along <= 1) & (np.linalg.norm(grid - a - along[:, None] * d,
                                                             axis=1) <= 1)
        keep = ((np.linalg.norm(grid - b, axis=1) <= 5) | tube) \
            & (np.abs(grid[:, 0]) <= length / 2) & (np.abs(grid[:, 1]) <= width / 2)
        hand = v.at(grid[keep, 0], grid[keep, 1], xy[ids != me, 0], xy[ids != me, 1],
                    facing[ids != me]).mean()
        assert share == pytest.approx(hand, abs=0.005)
