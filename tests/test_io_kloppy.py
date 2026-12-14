"""io/kloppy.py: a kloppy tracking dataset as the canonical tables. On every match of the open
data, read through kloppy's own SkillCorner reader, they are trackviz.io.skillcorner's, but for
the player in possession, which kloppy does not keep, and the roster's own frames and words; from
kloppy's other coordinate systems and orientations they come back the same; and a layer drawn from
positions draws from them. No other provider's data is read: the other conventions are kloppy's
own transforms of these matches."""
import numpy as np
import pandas as pd
import pytest
from conftest import DATA_DIR, requires_data

pytest.importorskip("kloppy")

from trackviz import cache, layers  # noqa: E402
from trackviz.io import kloppy as reader  # noqa: E402
from trackviz.io import skillcorner as sc  # noqa: E402
from trackviz.kinematics import SG_WINDOW  # noqa: E402

pytestmark = requires_data
MID, LIMIT = 1996435, 600
MATCHES = sc.match_ids() if (DATA_DIR / "matches").is_dir() else []
ROUNDING_M = 1e-9       # a transform there and back moves a coordinate by 2e-14 m at most


def _load(mid: int, **keywords: object):
    from kloppy import skillcorner
    return skillcorner.load(meta_data=str(sc.match_file(mid, "match.json")),
                            raw_data=str(sc.match_file(mid, "tracking_extrapolated.jsonl")),
                            **keywords)


@pytest.fixture(scope="module")
def few():
    """The first minute of one match's tracked frames, in the provider's own coordinates."""
    return _load(MID, coordinates="skillcorner", limit=LIMIT)


@pytest.mark.parametrize("mid", MATCHES)
def test_the_tables_are_the_native_reader_s_on_every_match(mid):
    """Read in the provider's coordinates with every frame that has a period, kloppy's players
    and frames are the native reader's, row for row and bit for bit, the team in possession
    included; so are the pitch, the ids and the home team's side in each period, which kloppy
    infers from where the players stand. The player in possession is empty, kloppy keeping none.
    The roster holds the sheet's players with their team, number and goalkeepers, and each one's
    first and last frame, the tracking's own, lie inside the sheet's."""
    match, frames, players = reader.tables(_load(mid, coordinates="skillcorner",
                                                 include_empty_frames=True))
    native = sc.read_match(mid)
    want_frames, want_players = sc.read_tracking(mid, match=native)
    pd.testing.assert_frame_equal(players, want_players, check_exact=True)
    kept = [c for c in frames.columns if c != "ball_poss_player_id"]
    pd.testing.assert_frame_equal(frames[kept], want_frames[kept], check_exact=True)
    assert frames["ball_poss_player_id"].isna().all()
    assert want_frames["ball_poss_player_id"].notna().any()
    assert (match.match_id, match.pitch_length, match.pitch_width, match.play_direction,
            match.team_ids) == (native.match_id, native.pitch_length, native.pitch_width,
                                native.play_direction, native.team_ids)
    mine, theirs = (r.set_index("player_id").sort_index() for r in (match.roster, native.roster))
    assert mine.index.equals(theirs.index)
    for column in ("team_id", "team", "jersey_number"):
        assert (mine[column] == theirs[column]).all(), column
    assert set(mine.index[mine["position"] == "GK"]) == set(theirs.index[theirs["position"]
                                                                         == "GK"])
    on = mine["start_frame"].notna()
    assert (on == theirs["start_frame"].notna()).all() and on.sum() >= 22
    assert (mine.loc[on, "start_frame"] >= theirs.loc[on, "start_frame"]).all()
    assert (mine.loc[on, "end_frame"] <= theirs.loc[on, "end_frame"]).all()


def test_kloppy_leaves_out_the_frames_with_no_player_unless_asked_and_one_of_a_limit(few):
    """Left to its defaults kloppy drops a frame that carries no player, which the native reader
    keeps with its period and clock, so those frames are the native reader's tracked ones; and
    kloppy 3.19.1's `limit` stops one frame short of what it is given."""
    assert len(few.records) == LIMIT - 1
    _, frames, players = reader.tables(few)
    _, native = sc.read_tracking(MID)
    tracked = np.sort(native["frame_id"].unique())[:LIMIT - 1]
    assert np.array_equal(frames["frame_id"].to_numpy(), tracked)
    assert np.array_equal(np.sort(players["frame_id"].unique()), tracked)


def test_another_coordinate_system_comes_back_in_the_same_metres(few):
    """kloppy's own system runs from 0 to 1 and Tracab's in centimetres: from either, the players
    and the ball come back the metres the provider gave, to a float's rounding."""
    from kloppy.domain import Provider
    _, frames, players = reader.tables(few)
    ball = ["ball_x", "ball_y", "ball_z"]
    for system in (Provider.KLOPPY, Provider.TRACAB):
        match, got_frames, got = reader.tables(few.transform(to_coordinate_system=system))
        assert (match.pitch_length, match.pitch_width) == (105.0, 68.0)
        assert np.abs(got[["x", "y"]].to_numpy() - players[["x", "y"]].to_numpy()).max() \
            < ROUNDING_M
        assert np.nanmax(np.abs(got_frames[ball].to_numpy() - frames[ball].to_numpy())) \
            < ROUNDING_M
        assert got_frames[ball].isna().equals(frames[ball].isna())


def test_an_orientation_goes_into_the_sheet_and_one_that_turns_with_the_ball_is_made_static():
    """The side the home team attacks is the sheet's, period by period, whatever the dataset's
    orientation, and where two readings give a period opposite sides the coordinates are a
    half-turn apart. An orientation that follows the ball is turned to the home team attacking
    left to right; kloppy builds one only where every frame has a team on the ball."""
    from kloppy.domain import Orientation
    alive = _load(MID, coordinates="skillcorner", limit=LIMIT, only_alive=True)
    match, frames, players = reader.tables(alive)
    assert match.play_direction == sc.read_match(MID).play_direction
    assert frames["ball_poss_team_id"].notna().all()
    away, _, turned = reader.tables(alive.transform(to_orientation=Orientation.STATIC_AWAY_HOME))
    assert set(away.play_direction) == {"right_to_left"}
    flip = np.array([a != b for a, b in zip(match.play_direction, away.play_direction)])
    sign = np.where(flip[players["period"].to_numpy() - 1], -1.0, 1.0)
    assert flip.any()
    for axis in ("x", "y"):
        assert np.abs(turned[axis] - sign * players[axis]).max() < ROUNDING_M
    owning = alive.transform(to_orientation=Orientation.BALL_OWNING_TEAM)
    assert owning.metadata.orientation == Orientation.BALL_OWNING_TEAM
    static, _, got = reader.tables(owning)
    home, _, want = reader.tables(alive.transform(to_orientation=Orientation.STATIC_HOME_AWAY))
    assert set(static.play_direction) == set(home.play_direction) == {"left_to_right"}
    assert np.abs(got[["x", "y"]].to_numpy() - want[["x", "y"]].to_numpy()).max() < ROUNDING_M


def test_ids_stay_the_provider_s_where_they_are_not_whole_numbers_and_a_match_needs_one(few):
    """A provider whose ids are not numbers keeps them as kloppy gives them; SkillCorner's, whole
    numbers, are integers as the native reader's are, unless two of them are the same number; and
    a dataset that names no match is given one, the sheet's id and the match's the same."""
    assert reader._ids(["7", "12"]) == {"7": 7, "12": 12}
    assert reader._ids(["home_7", "12"]) == {"home_7": "home_7", "12": "12"}
    assert reader._ids(["7", "07"]) == {"7": "7", "07": "07"}
    match, _, players = reader.tables(few, match_id="a friendly")
    assert match.match_id == match.sheet["id"] == "a friendly"
    assert players["player_id"].dtype == np.int64
    own, _, _ = reader.tables(few)
    assert own.match_id == own.sheet["id"] == MID


def test_a_layer_drawn_from_positions_draws_from_a_kloppy_scene(few, monkeypatch):
    """`scene` serves the dataset's frames with the velocities the cache derives, the same
    numbers away from the end of what was loaded, where the centred filter's window runs out.
    The standard figure of the movement and the Voronoi cells draws from it: the teams and the
    date as its chips, with no competition, round or score, the dataset carrying none, and the
    package's default kits, the sheet giving none."""
    import matplotlib.pyplot as plt

    from trackviz import kitcolours, style
    from trackviz.viz import canvas
    scene = reader.scene(few)
    assert scene.events.empty and scene.marks.empty and scene.phases.empty
    inside = scene.frames["frame_id"].to_numpy()[:-SG_WINDOW]
    mine = scene.players[scene.players["frame_id"].isin(inside)].sort_values(
        ["frame_id", "player_id"], ignore_index=True)
    cached = cache.load(MID)
    cached = cached[cached["frame_id"].isin(inside)].sort_values(["frame_id", "player_id"],
                                                                  ignore_index=True)
    assert len(mine) == len(cached) > 0
    for column in ("vx", "vy", "vx_causal", "vy_causal"):
        assert np.allclose(mine[column], cached[column], atol=1e-5, equal_nan=True), column
    frame = int(inside[len(inside) // 2])
    given, laid = {}, canvas.canvas
    monkeypatch.setattr(canvas, "canvas", lambda *a, **k: given.update(k) or laid(*a, **k))
    c = canvas.figure(scene, frame, [layers.get("movement"), layers.get("dominant_regions")])
    bare = canvas.figure(scene, frame, [layers.get("block")])      # no team given: draws nothing
    try:
        home, away = (t.name for t in few.metadata.teams)
        assert given["chips"] == ("", "", f"{home} v {away}", "1 Feb 2025")
        assert given.get("bug") is None
        kits = kitcolours.match_kits(scene.match.sheet, style.avoid(c.theme.palette))
        assert all("default" in kits[side].source for side in ("home", "away"))
        # the layers' own drawing, over what the same frame draws without them: a cell a player
        assert len(c.ax.patches) - len(bare.ax.patches) >= 22
    finally:
        plt.close(c.fig)
        plt.close(bare.fig)


def test_the_layers_that_read_positions_run_on_a_kloppy_scene(few):
    """Pitch control reads the frame alone; the block, the accessible space and its cover shadows
    read the team they are asked for, the dataset carrying no phase to say who has the ball, and
    draw nothing left to find it."""
    pytest.importorskip("databallpy")
    pytest.importorskip("accessible_space")
    scene = reader.scene(few)
    with_ball = scene.frames.dropna(subset=["ball_x"])["frame_id"]
    ctx = scene.at(int(with_ball.iloc[len(with_ball) // 2]))
    (control,) = layers.run(layers.get("pitch_control"), ctx)
    assert np.isfinite(control.values).all() and control.values.min() < 0.5 < control.values.max()
    (hull,) = layers.run(layers.get("block", team="away"), ctx)
    assert {m.team for m in hull.marks} == {"away"}
    assert layers.run(layers.get("block"), ctx)[0].marks == ()
    (space,) = layers.run(layers.get("accessible_space", team="home"), ctx)
    assert space.values.max() > 0
    (shadows,) = layers.run(layers.get("cover_shadow", team="home"), ctx)
    assert len(shadows.values) == 11


def test_a_dataset_loaded_at_a_fraction_of_its_frames_gives_its_tables_and_no_scene():
    """Loaded at half its frames, kloppy's dataset keeps the full frame rate in its metadata while
    its frame ids go two by two: the tables come out as they are, and the scene is refused, since
    no velocity could be derived from it."""
    half = _load(MID, coordinates="skillcorner", limit=LIMIT, sample_rate=1 / 2)
    _, frames, players = reader.tables(half)
    assert half.metadata.frame_rate == sc.FPS and len(players) == 22 * len(frames) > 0
    assert (np.diff(frames["frame_id"]) == 2).all()
    with pytest.raises(ValueError, match="every frame"):
        reader.scene(half)


def test_a_dataset_that_does_not_say_which_way_the_teams_attack_is_refused(few):
    """The sheet carries each team's side per period: a dataset with no orientation is refused,
    not guessed."""
    from dataclasses import replace

    from kloppy.domain import Orientation, TrackingDataset
    unset = TrackingDataset(records=few.records,
                            metadata=replace(few.metadata, orientation=Orientation.NOT_SET))
    with pytest.raises(ValueError, match="which way"):
        reader.tables(unset)
