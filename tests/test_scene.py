"""scene.py: a match served frame by frame, each frame's players the same rows a full filter
finds, and the events under way un-mirrored."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import events
from trackviz.scene import Scene

pytestmark = requires_data


@pytest.fixture(scope="module")
def scene():
    return Scene.load(1996435)


def test_a_frame_holds_its_players_as_a_full_filter_finds_them(scene):
    """The control is the plain boolean filter over the whole table, on frames spread over the
    match, the first and the last included. A frame carries all 22 or nothing
    (tests/test_data_contract.py), and both kinds are in the sample."""
    ids = scene.frames.index.to_numpy()
    sizes = set()
    for f in np.r_[ids[:1], ids[::2500], ids[-1:]]:
        ctx = scene.at(int(f))
        expected = scene.players[scene.players["frame_id"] == f]
        pd.testing.assert_frame_equal(ctx.players.reset_index(drop=True),
                                      expected.reset_index(drop=True))
        assert ctx.frame["frame_id"] == f
        sizes.add(len(ctx.players))
    assert sizes == {0, 22}


def test_the_events_are_the_ones_under_way_and_un_mirrored(scene):
    f = 28183
    ctx = scene.at(f)
    assert len(ctx.events) and ((ctx.events.frame_start <= f) & (f <= ctx.events.frame_end)).all()
    raw = events.active(scene.events, f)
    assert ctx.events.index.equals(raw.index)
    # un-mirrored: the carrier's events sit on the tracking, not on the mirrored side
    from trackviz.io.skillcorner import read_events
    mirrored = read_events(1996435).loc[ctx.events.index]
    flips = events.sign(mirrored["attacking_side"]) < 0
    assert np.allclose(ctx.events.loc[flips, "x_start"], -mirrored.loc[flips, "x_start"],
                       equal_nan=True)


def test_a_frame_that_is_not_tracked_is_refused(scene):
    with pytest.raises(KeyError, match="not a tracked frame"):
        scene.at(-1)


def test_a_moved_frame_says_who_moved(scene):
    ctx = scene.at(28183, moved=frozenset({973078}))
    assert ctx.moved == frozenset({973078}) and ctx.scene is scene


def test_a_stretch_of_frames_is_every_row_between_them(scene):
    got = scene.between(28150, 28160)
    expected = scene.players[scene.players["frame_id"].between(28150, 28160)]
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True))
    assert len(got) == 11 * 22


def test_the_score_follows_the_goals_and_ends_as_the_sheet_says(scene):
    """Klimala's goal at 28199 makes it 2-0; the last frame holds the sheet's final score."""
    assert scene.score(28183) == {"home": 1, "away": 0}
    assert scene.score(28206) == {"home": 2, "away": 0}
    sheet = scene.match.sheet
    assert scene.score(int(scene.frames.index[-1])) == {"home": sheet["home_team_score"],
                                                        "away": sheet["away_team_score"]}


def test_the_clock_reads_as_the_broadcast_does(scene):
    assert scene.clock(28183) == "2H 45:15"
    first = int(scene.frames.index[0])
    assert scene.clock(first).startswith("1H 00:")


def test_a_possession_s_passing_moment_is_its_pass_and_its_figure_draws_there(scene):
    """On every possession of 1996435 that targets an option, the passing moment is that option's
    peak frame, the provider's own pass frame; a possession that ends in a shot has none, and an id
    that is not an event raises. At the moment found the carrier is on the ball, the targeted
    option is a lane from him to its player, and the standard figure draws every lane there: it
    holds at least a patch a lane more than the same figure with a layer that draws nothing."""
    import matplotlib.pyplot as plt

    from trackviz import layers
    from trackviz.viz import canvas
    ev = scene.events
    peak = ev.set_index("event_id")["peak_passing_option_frame"]
    pp = ev[(ev["event_type"] == "player_possession")
            & ev["targeted_passing_option_event_id"].notna()]
    assert len(pp) > 500
    got = [scene.passing_moment(e) for e in pp["event_id"]]
    assert got == [int(peak[o]) for o in pp["targeted_passing_option_event_id"]]
    shot = ev.loc[(ev["event_type"] == "player_possession") & (ev["end_type"] == "shot"),
                  "event_id"].iloc[0]
    assert scene.passing_moment(shot) is None
    with pytest.raises(KeyError, match="not an event"):
        scene.passing_moment("no_such_id")
    p = pp.iloc[len(pp) // 2]
    frame = scene.passing_moment(p["event_id"])
    assert events.carrier(scene.at(frame).events) == int(p["player_id"])
    (lanes, *_) = layers.run(layers.get("passing_options", xc=False), scene.at(frame))
    target = int(ev.set_index("event_id").loc[p["targeted_passing_option_event_id"], "player_id"])
    assert (int(p["player_id"]), target) in set(zip(lanes.pairs["from_id"], lanes.pairs["to_id"]))
    c = canvas.figure(scene, frame, [layers.get("passing_options", xc=False)])
    bare = canvas.figure(scene, frame, [layers.get("runs", players=())])
    try:
        assert len(c.ax.patches) - len(bare.ax.patches) >= len(lanes.pairs) >= 1
    finally:
        plt.close(c.fig)
        plt.close(bare.fig)


def test_the_touches_are_the_ones_the_audit_counts_and_are_built_once(scene):
    """The control is docs/data_specs/audit_samples.py's path: the phases' frames in play, the raw
    tracking and the mirrored events, against the scene's cache and un-mirrored tables."""
    from trackviz import offside
    from trackviz.io import skillcorner as sc
    from trackviz.phases import frame_lookup
    match = sc.read_match(1996435)
    lookup, _ = frame_lookup(sc.read_phases(1996435))
    frames, players = sc.read_tracking(1996435, match=match)
    n = int(frames.frame_id.max()) + 1
    in_play = np.zeros(n, bool)
    in_play[:min(n, len(lookup))] = lookup[:n] >= 0
    ev = sc.read_events(1996435)
    expected = offside.touches(ev[ev.event_type == "player_possession"], in_play, frames,
                               players, match)
    assert np.array_equal(scene.in_play, in_play)
    pd.testing.assert_frame_equal(scene.touches, expected)
    assert scene.touches is scene.touches and scene.offside_reading is scene.offside_reading
