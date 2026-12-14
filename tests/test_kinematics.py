"""kinematics.py: exact on clean tracks, nothing leaks across the end of a run, and the causal
filter reads only the past, without lag."""
import numpy as np
import pandas as pd

from trackviz import kinematics

FPS = 10.0


def _track(xs, frames=None, player_id=1, period=1):
    frames = np.arange(len(xs)) if frames is None else np.asarray(frames)
    return pd.DataFrame({"frame_id": frames, "period": period, "player_id": player_id,
                         "x": np.asarray(xs, float), "y": 0.0})


def _vx(xs, causal=False):
    return kinematics.velocities(_track(xs), FPS, causal=causal).vx.to_numpy()


def test_a_constant_velocity_is_recovered_exactly_edges_included():
    """0.5 m a frame at 10 fps is 5 m/s, to the last frame of the run."""
    v = kinematics.velocities(_track(0.5 * np.arange(40)), FPS)
    assert np.allclose(v.vx, 5.0) and np.allclose(v.vy, 0.0) and np.allclose(v.vel, 5.0)


def test_no_smoothing_crosses_a_gap_in_frames():
    """2 m/s, then 30 untracked frames, then -3 m/s: each run keeps its own speed."""
    first = 0.2 * np.arange(20)
    second = 50.0 - 0.3 * np.arange(20)
    frames = np.r_[np.arange(20), np.arange(50, 70)]
    v = kinematics.velocities(_track(np.r_[first, second], frames), FPS)
    assert np.allclose(v.vx[:20], 2.0) and np.allclose(v.vx[20:], -3.0)


def test_a_broken_track_is_cut_and_does_not_smear_into_its_neighbours():
    """A 15 m jump in one frame is 150 m/s: the run is cut there and both halves keep 3 m/s."""
    xs = 0.3 * np.arange(40)
    xs[20:] += 15.0
    v = kinematics.velocities(_track(xs), FPS)
    assert np.allclose(v.vx, 3.0)
    assert (v.vel.dropna() <= kinematics.MAX_SPEED_MS).all()


def test_short_runs_fall_back_to_the_gradient_and_a_lone_frame_has_no_velocity():
    v = kinematics.velocities(_track([0.0, 0.4, 0.8, 1.2, 100.0], frames=[0, 1, 2, 3, 9]), FPS)
    assert np.allclose(v.vx[:4], 4.0)
    assert np.isnan(v.vx.iloc[4])


def test_the_causal_filter_reads_only_the_past():
    """Bending the track from frame 25 leaves the causal velocities of frames 10 to 24 as they
    were, while the centred ones there change. Before frame 10 there is no causal velocity."""
    xs = 0.5 * np.arange(40) + 0.05 * np.sin(np.arange(40))
    bent = xs.copy()
    bent[25:] += np.linspace(0.0, 8.0, 15)
    assert np.isfinite(_vx(xs, causal=True)[10:25]).all()
    assert np.array_equal(_vx(xs, causal=True)[:25], _vx(bent, causal=True)[:25], equal_nan=True)
    assert not np.allclose(_vx(xs)[:25], _vx(bent)[:25])


def test_the_causal_filter_waits_for_a_full_window_then_is_exact_under_acceleration():
    """A run's first SG_WINDOW - 1 frames have no past window; then 2 m/s² from rest comes back as
    v = 2t exactly, which a filter evaluated anywhere but its window's last frame would miss."""
    t = np.arange(40) / FPS
    v = _vx(t ** 2, causal=True)
    lag = kinematics.SG_WINDOW - 1
    assert np.isnan(v[:lag]).all() and np.allclose(v[lag:], 2.0 * t[lag:])


def test_a_smoothed_speed_past_the_limit_is_left_nan_not_capped():
    """At 2 m/s² every step stays under MAX_SPEED_MS while the last frame's speed passes it: that
    frame gets no velocity, every other frame its exact one."""
    v0 = kinematics.MAX_SPEED_MS - 2.15     # last step 0.05 m/s under, last frame 0.05 over
    t = np.arange(12) / FPS
    v = _vx(v0 * t + t ** 2)
    assert np.isnan(v[-1]) and np.allclose(v[:-1], v0 + 2.0 * t[:-1])


def test_a_missing_position_has_no_velocity_and_cuts_the_run():
    """A frame without a position splits its run: it gets no velocity and both sides keep 3 m/s."""
    xs = 0.3 * np.arange(40)
    xs[20] = np.nan
    v = _vx(xs)
    assert np.isnan(v[20]) and np.allclose(np.delete(v, 20), 3.0)


def test_periods_and_players_are_separate_runs_and_the_index_is_kept():
    a = _track(0.1 * np.arange(15), player_id=7, period=1)
    b = _track(-0.2 * np.arange(15), player_id=7, period=2)
    c = _track(0.6 * np.arange(15), player_id=8, period=1)
    mixed = pd.concat([c, b, a], ignore_index=True).sample(frac=1.0, random_state=0)
    v = kinematics.velocities(mixed, FPS)
    assert v.index.equals(mixed.index)
    expected = np.select([mixed.player_id == 8, mixed.period == 1], [6.0, 1.0], default=-2.0)
    assert np.allclose(v.vx, expected)
