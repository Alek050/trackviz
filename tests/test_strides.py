"""strides.py: the match of a body with no pose to a measured one, on libraries made by hand."""
import numpy as np
import pytest

from trackviz import pose, strides

OFFSETS = np.array(strides.OFFSETS_S)


def _along(t, speed, accel):
    return speed * t + accel * t ** 2 / 2


def _run(player, n, speed, accel, seed, facing=0.0, ball=(30.0, 4.0)):
    """A run of n pose frames of one player along +x from `speed` at a steady `accel`, every row
    with joints of its own so one row is told from the next."""
    t = np.arange(n) / pose.POSE_FPS
    moves = np.stack([np.stack([_along(t + o, speed, accel) - _along(t, speed, accel),
                                np.zeros(n)], 1) for o in OFFSETS], 1)
    joints = np.random.default_rng(seed).normal(0, 0.3, (n, len(pose.JOINTS), 3))
    return {"joints": joints.astype(np.float32), "err": np.full((n, len(pose.JOINTS)), 0.05),
            "moves": moves.astype(np.float32), "ball": np.tile(np.float32(ball), (n, 1)),
            "facing": np.full(n, facing, np.float32), "match": np.full(n, 1),
            "player": np.full(n, player), "frame": 100 + np.arange(n),
            "following": np.r_[np.arange(1, n), -1]}


def _library(*runs):
    starts = np.cumsum([0, *(len(r["frame"]) for r in runs)])
    following = np.concatenate([np.where(r["following"] < 0, -1, r["following"] + s)
                                for r, s in zip(runs, starts)])
    fields = ("joints", "err", "moves", "ball", "facing", "match", "player", "frame")
    return strides.Library(*(np.concatenate([r[f] for r in runs]) for f in fields), following)


def _window(lib, n=40, covered=(10, 30)):
    """The library's first n rows as a window of one player, his frames `covered` with no body."""
    t = np.arange(n) / pose.POSE_FPS
    tracked = np.stack([_along(t, 3.0, 4.0), np.zeros(n)], 1)[:, None]
    joints = lib.joints[:n, None].astype(float) + np.c_[tracked[:, 0], np.zeros(n)][:, None, None]
    seen = np.ones((n, 1), bool)
    seen[slice(*covered)] = False
    return {"tracked": tracked, "ball": tracked[:, 0] + lib.ball[:n], "seen": seen,
            "joints": np.where(seen[..., None, None], joints, np.nan),
            "moves": lib.moves[:n, None].astype(float)}, joints


@pytest.fixture(scope="module")
def lib():
    return _library(_run(7, 60, 3.0, 4.0, seed=0), _run(8, 60, 1.0, 0.5, seed=1))


def test_a_covered_stretch_is_given_back_by_a_library_that_still_holds_it(lib):
    """The case with a known answer: each covered frame takes the row it was, in phase from the
    measured frame before, and its joints come back up to where the blend into the next measured
    frame starts."""
    window, joints = _window(lib)
    out = strides.dress(lib, **window)
    assert (out.donor[10:30, 0] == np.arange(10, 30)).all()
    assert (out.donor[~out.cells] == -1).all() and (out.cells == ~window["seen"]).all()
    exact = slice(10, 30 - strides.BLEND_FRAMES)
    assert np.allclose(out.joints[exact, 0], joints[exact, 0], atol=1e-5)
    assert np.isnan(out.joints[window["seen"]]).all()


def test_the_last_frames_of_a_stretch_blend_into_the_measured_frame_after_it(lib):
    """One frame before the measured one the body is 6 parts in 7 that frame's posture."""
    window, joints = _window(lib)
    out = strides.dress(lib, **window)
    own = lib.joints[29].astype(float)
    after = lib.joints[30].astype(float)
    w = strides.BLEND_FRAMES / (strides.BLEND_FRAMES + 1)
    at = np.r_[window["tracked"][29, 0], 0]
    assert np.allclose(out.joints[29, 0], (1 - w) * own + w * after + at, atol=1e-5)


def test_no_donor_comes_from_the_frames_barred_to_a_player(lib):
    window, _ = _window(lib)
    out = strides.dress(lib, **window, barred=[(1, 7, 100, 159)])
    assert (lib.player[out.donor[10:30, 0]] == 8).all()
    half = strides.dress(lib, **window, barred=[(1, 7, 100, 139)])
    assert (lib.frame[half.donor[10:30, 0]] >= 140).all()


def test_a_donor_is_not_followed_into_the_barred_frames(lib):
    """The nearest bodies lie just before the barred frames: a donor taken there is left where its
    run reaches them, and with nothing barred the same run is followed through."""
    window, _ = _window(lib, n=50, covered=(10, 45))
    free = strides.dress(lib, **window)
    assert (free.donor[10:45, 0] == np.arange(10, 45)).all()
    out = strides.dress(lib, **window, barred=[(1, 7, 125, 159)])
    donor = out.donor[10:45, 0]
    assert (donor[:15] == np.arange(10, 25)).all()
    assert not ((lib.player[donor] == 7) & (lib.frame[donor] >= 125)).any()


def test_a_players_own_bodies_are_taken_where_the_library_holds_him(lib):
    window, _ = _window(lib)
    own = strides.dress(lib, **window, own=[(1, 8)])
    assert (lib.player[own.donor[10:30, 0]] == 8).all()
    unknown = strides.dress(lib, **window, own=[(1, 99)])
    assert (unknown.donor[10:30, 0] == np.arange(10, 30)).all()


def test_only_the_long_gaps_and_the_ones_at_an_end_are_dressed():
    """A gap of GAP_FRAMES or fewer between two measured frames is bridged from them."""
    seen = np.ones(40, bool)
    seen[5:5 + strides.GAP_FRAMES] = False
    seen[20:30] = False
    seen[37:] = False
    assert strides.stretches(seen) == [(20, 30), (37, 40)]
    seen[:2] = False
    assert strides.stretches(seen)[0] == (0, 2)


def test_a_slow_body_faces_the_ball_and_a_fast_one_the_way_it_moves():
    """A donor that stands facing +x, for a body that stands with the ball at +y, turns a quarter
    turn; a donor running along +x, for a body running along +y, turns the same whatever the
    ball."""
    lib = _library(_run(7, 30, 0.0, 0.0, seed=0), _run(8, 30, 5.0, 0.0, seed=1))
    still, ball = np.zeros((4, 2)), np.array([0.0, 10.0])
    assert lib.turn(0, still, ball, "travel") == pytest.approx(np.pi / 2)
    up = OFFSETS[:, None] * np.array([0.0, 5.0])
    for where in (ball, -ball, np.array([7.0, 0.0])):
        assert lib.turn(30, up, where, "travel") == pytest.approx(np.pi / 2)
    # in the ball's frame the donor, with the ball at (30, 4), turns until it has it at +y
    assert lib.turn(30, up, ball, "ball") == pytest.approx(np.pi / 2 - np.arctan2(4.0, 30.0))


def test_the_features_do_not_change_when_the_whole_scene_turns():
    rng = np.random.default_rng(3)
    moves, ball = rng.normal(0, 1, (5, 4, 2)), rng.normal(0, 20, (5, 2))
    by = 1.1
    turn = np.array([[np.cos(by), -np.sin(by)], [np.sin(by), np.cos(by)]])
    for frame in strides.FRAMES:
        assert np.allclose(strides.features(moves, ball, frame),
                           strides.features(moves @ turn.T, ball @ turn.T, frame))
    far = strides.features(moves, 100 * ball / np.linalg.norm(ball, axis=1, keepdims=True), "ball")
    assert np.allclose(far[:, 8], strides.BALL_WEIGHT * strides.BALL_M)


def test_displacements_read_a_steady_run_exactly_and_keep_its_speed_past_the_ends():
    t = np.arange(30) / pose.POSE_FPS
    tracked = t[:, None, None] * np.array([3.0, -1.0])
    assert np.allclose(strides.displacements(tracked)[:, 0], OFFSETS[:, None] * [3.0, -1.0])


def test_a_point_is_read_between_tracked_frames_as_catmull_rom_reads_it():
    """On a steady run a point half way between two frames is half way between their points,
    with a neighbour missing as with all four; on a tracked frame it is that frame's point."""
    track = np.full((6, 2, 2), np.nan)
    track[:, 0] = np.arange(6)[:, None] * np.array([2.0, 1.0])
    track[2:4, 1] = track[2:4, 0]
    at, column = np.array([2.5, 2.5, 3.0, 4.5]), np.array([0, 1, 1, 1])
    got = strides._read(track, at, column)
    assert np.allclose(got[:3], [[5.0, 2.5], [5.0, 2.5], [6.0, 3.0]])
    assert np.isnan(got[3]).all()


def test_a_frame_that_is_not_one_of_the_two_is_refused(lib):
    window, _ = _window(lib)
    with pytest.raises(ValueError, match="travel"):
        strides.dress(lib, **window, frame="goal")
