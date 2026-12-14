"""phases.py: the frame lookup, the half-turn that places a phase, and possession by phase."""
import numpy as np
import pandas as pd
from conftest import requires_data

from trackviz import cache, phases
from trackviz.io import skillcorner as sc


def test_a_shared_frame_goes_to_the_earlier_phase_and_is_counted():
    ph = pd.DataFrame({"frame_start": [0, 5, 20], "frame_end": [5, 9, 25]})
    lookup, shared = phases.frame_lookup(ph)
    assert (lookup[5], lookup[6], lookup[12], lookup[20]) == (0, 1, -1, 2)
    assert shared == 1


def test_possession_is_the_phases_team_and_none_where_the_ball_is_out_of_play():
    frames = pd.DataFrame({"frame_id": [0, 1, 2, 3, 40],
                           "ball_poss_team_id": pd.array([1, 1, 2, None, 1], dtype="Int64")})
    ph = pd.DataFrame({"frame_start": [1], "frame_end": [2], "team_in_possession_id": [9]})
    got = phases.possession(frames, ph).ball_poss_team_id
    assert str(got.dtype) == "Int64" and got.tolist()[1:3] == [9, 9]
    assert got[[0, 3, 4]].isna().all()


def _gap_to_ball(ph, at):
    g = np.hypot(*(ph[["x_start", "y_start"]].to_numpy() - at).T)
    return g[~np.isnan(g)]


def test_a_phase_is_said_with_its_team_first_and_its_block_where_it_has_one():
    row = pd.Series({"team_in_possession_phase_type": "create",
                     "team_out_of_possession_phase_type": "medium_block"})
    assert phases.words(row, "Sydney FC") == "Sydney FC: create against a medium block"
    row = pd.Series({"team_in_possession_phase_type": "quick_break",
                     "team_out_of_possession_phase_type": "defending_quick_break"})
    assert phases.words(row, "Adelaide United") == "Adelaide United: quick break"


@requires_data
def test_the_phase_layer_heads_its_key_with_the_phase_and_marks_where_it_began_on_the_ball():
    """On 1996435, three frames into a phase that starts on a tracked frame: its words head the
    key, naming the team in possession by the sheet, and its point is the ball at the phase's first
    frame, within 0.5 m; out of play nothing is drawn, and a moved frame offers nothing."""
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ph = scene.phases.dropna(subset=["x_start"])
    ph = ph[ph["frame_start"].isin(scene.frames.index) & (ph["frame_end"] - ph["frame_start"] > 5)]
    row = ph.iloc[len(ph) // 2]
    t = int(row["frame_start"]) + 3
    (out,) = layers.run(layers.get("phases"), scene.at(t))
    side = "home" if row["team_in_possession_id"] == scene.match.team_ids["home"] else "away"
    assert out.heading == phases.words(row, scene.match.sheet[f"{side}_team"]["short_name"])
    ball = scene.frames.loc[int(row["frame_start"]), ["ball_x", "ball_y"]].to_numpy(float)
    assert np.hypot(*(out.marks[0].xy[0] - ball)) < 0.5 and out.style == "phase"
    out_of_play = next(f for f in scene.frames.index[::-1] if not scene.in_play[f])
    (none,) = layers.run(layers.get("phases"), scene.at(int(out_of_play)))
    assert none.marks == ()
    ctx = scene.at(t, moved=frozenset({1}))
    assert layers.run(layers.get("phases"), ctx) == ()


@requires_data
def test_right_to_left_phases_start_on_the_ball_only_once_turned():
    """On every match, a phase's coordinates are mirrored for its own team: turned with its side,
    a right-to-left phase starts on the ball; left mirrored, across the pitch. Phases without
    coordinates are left out."""
    for mid in sc.match_ids():
        raw = sc.read_phases(mid, columns=["frame_start", "x_start", "y_start", "attacking_side"])
        raw = raw[raw.attacking_side == "right_to_left"].dropna()
        ball = cache.load(mid, "frames", columns=["frame_id", "ball_x", "ball_y"])
        at = ball.set_index("frame_id").reindex(raw.frame_start.astype(int)).to_numpy()
        assert len(_gap_to_ball(raw, at)) > 150, mid
        assert np.median(_gap_to_ball(phases.unmirror(raw), at)) < 0.5, mid
        assert np.median(_gap_to_ball(raw, at)) > 50, mid
