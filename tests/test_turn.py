"""viz/turn.py: an upright pitch draws the frame and each output turned a quarter, its goal on top,
keeping the drawing's handedness, and lays out the box it shows and its rooms turned; the frame
as tracked is left as it is."""
import numpy as np
import pandas as pd
import pytest

from trackviz import layers
from trackviz.io import Match
from trackviz.viz import pitch, turn

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2]}), {})
PLAYERS = pd.DataFrame({"frame_id": 1, "player_id": [1, 2], "team": "home", "x": [50.0, 10.0],
                        "y": [30.0, -5.0], "vx": [1.0, 0.0], "vy": [0.0, 2.0]})
FRAME = pd.Series({"frame_id": 1, "period": 1, "ball_x": 40.0, "ball_y": -10.0, "ball_z": 0.5})


def test_a_half_stands_upright_with_its_goal_on_top_unless_asked_otherwise():
    assert turn.sense("right") == 1 and turn.sense("left") == -1
    assert turn.sense("right", vertical=False) == 0
    assert turn.sense(None) == turn.sense((0, 20, -10, 10)) == 0
    assert turn.sense(None, vertical=True) == 1
    assert turn.sense((-50, -10, -10, 10), vertical=True) == -1


def test_a_point_turns_a_quarter_to_its_goal_on_top_and_nothing_is_mirrored():
    """(50, 30), near the right goal on the left of a team attacking it, is drawn high and on the
    left at turn 1, and its mirror image at -1 high and on the left too; three points keep the
    sense they wind in at either turn, so the drawing is turned and not mirrored."""
    assert turn.point(50.0, 30.0, 1) == (-30.0, 50.0)
    assert turn.point(-50.0, -30.0, -1) == (-30.0, 50.0)
    tri = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 5.0]])

    def winding(p):
        (ax, ay), (bx, by) = p[1] - p[0], p[2] - p[0]
        return np.sign(ax * by - ay * bx)
    for s in (1, -1):
        assert winding(np.c_[turn.point(tri[:, 0], tri[:, 1], s)]) == winding(tri)


def test_a_box_and_its_rooms_turn_with_the_pitch():
    """Either half stands in one box, its goal line's room on top; a box of one's own by the right
    goal line has that room on top at turn 1 and at the bottom at -1."""
    pad = pitch.PAD_M
    upright = (-34 - pad, 34 + pad, -pad, 52.5 + pad)
    assert turn.box(pitch.view(105, 68, "right"), 1) == pytest.approx(upright)
    assert turn.box(pitch.view(105, 68, "left"), -1) == pytest.approx(upright)
    rooms = pitch.rooms(105, 68, (10, 55.5, -20, 20))
    assert rooms == (0, 0, pad, 0)
    assert turn.rooms(rooms, 1) == (0, 0, 0, pad) and turn.rooms(rooms, -1) == (0, pad, 0, 0)
    assert turn.box((10, 55.5, -20, 20), 0) == (10, 55.5, -20, 20) and turn.rooms(rooms, 0) == rooms


def test_a_label_turns_with_its_line_and_never_reads_upside_down():
    assert turn.angle(0, 1) == 90 and turn.angle(90, 1) == 0 and turn.angle(-45, -1) == 45
    assert all(-90 < turn.angle(a, s) <= 90 for a in range(-89, 91, 7) for s in (1, -1))


def test_the_frame_turns_for_drawing_and_its_match_shows_the_pitch_turned():
    ctx = layers.Context(MATCH, FRAME, PLAYERS)
    see = turn.context(ctx, 1)
    assert see.players[["x", "y"]].to_numpy().tolist() == [[-30.0, 50.0], [5.0, 10.0]]
    assert see.players[["vx", "vy"]].to_numpy().tolist() == [[0.0, 1.0], [-2.0, 0.0]]
    assert (see.frame["ball_x"], see.frame["ball_y"], see.frame["ball_z"]) == (10.0, 40.0, 0.5)
    assert (see.match.pitch_length, see.match.pitch_width) == (68.0, 105.0)
    assert see.match.roster is MATCH.roster
    assert ctx.players["x"].tolist() == [50.0, 10.0] and ctx.frame["ball_x"] == 40.0
    assert turn.context(ctx, 0) is ctx


def test_each_output_s_geometry_turns_and_a_value_per_player_is_as_it_is():
    """A field's cell at (50, 30) lands at (-30, 50) at turn 1 and at (30, -50) at turn -1, its
    grids ascending and its size turned with it; a label's point and angle turn, and a path's
    points and velocities; a value per player reads the turned frame, so it is as it is."""
    x, y = np.arange(-52.0, 53.0, 2.0), np.arange(-34.0, 35.0, 2.0)
    v = np.zeros((len(y), len(x)))
    v[np.searchsorted(y, 30), np.searchsorted(x, 50)] = 1
    field = layers.Surface(x=x, y=y, values=v, size=v.copy())
    for s, at in ((1, (-30.0, 50.0)), (-1, (30.0, -50.0))):
        t = turn.output(field, s)
        iy, ix = np.argwhere(t.values == 1)[0]
        assert (t.x[ix], t.y[iy]) == at
        assert (np.diff(t.x) > 0).all() and (np.diff(t.y) > 0).all()
        assert np.array_equal(t.size, t.values)
    label = layers.Mark("label", np.array([[50.0, 30.0]]), text="Last line", angle=0.0)
    m = turn.output(layers.Marks(marks=(label,)), 1).marks[0]
    assert m.xy.tolist() == [[-30.0, 50.0]] and m.angle == 90
    p = turn.output(layers.Paths(points=PLAYERS.assign(frame_id=[1, 2])), 1).points
    assert p[["x", "y", "vx", "vy"]].to_numpy().tolist() == [[-30, 50, 0, 1], [5, 10, -2, 0]]
    per = layers.PerPlayer(values=pd.Series([True], index=[1]))
    assert turn.output(per, 1) is per and turn.output(field, 0) is field
