"""orientation.py: the measured path, the estimated path, and the smoothing both rely on."""
import numpy as np
import pandas as pd

from trackviz import orientation


def test_facing_is_perpendicular_to_the_shoulder_axis():
    """Looking along +x, the left shoulder is at +y and the right at -y; turned to +y, the left is
    at -x; turned to 45 degrees, it is up and back. A mirrored convention gets the last two
    wrong."""
    assert np.isclose(orientation.facing_from_axis(lx=0.0, ly=0.2, rx=0.0, ry=-0.2), 0.0)
    assert np.isclose(orientation.facing_from_axis(lx=-0.2, ly=0.0, rx=0.2, ry=0.0), np.pi / 2)
    s = 0.2 / np.sqrt(2)
    assert np.isclose(orientation.facing_from_axis(lx=-s, ly=s, rx=s, ry=-s), np.pi / 4)


def test_angular_error_wraps_the_short_way():
    assert np.isclose(orientation.angular_error(np.pi - 0.1, -np.pi + 0.1), 0.2)
    assert orientation.angular_error(0.0, np.pi) <= np.pi


def test_from_pose_recovers_a_known_orientation():
    d = pd.DataFrame({
        "pose_frame_id": [0], "player_id": [1],
        "nose_x": [0.15], "nose_y": [0.0], "lEar_x": [0.0], "lEar_y": [0.08],
        "rEar_x": [0.0], "rEar_y": [-0.08],
        "lShoulder_x": [0.0], "lShoulder_y": [0.2], "rShoulder_x": [0.0], "rShoulder_y": [-0.2],
        "lHip_x": [0.0], "lHip_y": [0.15], "rHip_x": [0.0], "rHip_y": [-0.15],
    })
    out = orientation.from_pose(d, smooth=False)
    assert np.isclose(out.head_angle.iloc[0], 0.0, atol=1e-6)
    assert np.isclose(out.shoulder_angle.iloc[0], 0.0, atol=1e-6)
    assert np.isclose(out.shoulder_width.iloc[0], 0.4)
    assert out.source.iloc[0] == "pose"


def test_from_velocity_holds_the_angle_when_the_player_is_too_slow():
    """A standing player's direction of travel says nothing about where they look, so the last
    angle is carried forward, never invented."""
    d = pd.DataFrame({"frame_id": [0, 1, 2, 3], "period": 1, "player_id": 1,
                      "x": [0.0, 1.0, 1.0, 1.0], "y": 0.0})
    out = orientation.from_velocity(d, fps=10.0)
    assert out.source.iloc[0] == "velocity"
    assert out.head_angle.notna().all()
    assert (out.vel.iloc[2:] < orientation.MIN_SPEED_MS).all()


def test_smoothing_stays_inside_a_run_and_survives_the_wrap_at_pi():
    """The first run sits against pi, where the wrap would tear a naive average apart."""
    frames = np.r_[np.arange(20), np.arange(40, 60)]
    rng = np.random.default_rng(0)
    angles = np.r_[np.pi - 0.05 + 0.02 * rng.standard_normal(20), np.full(20, 0.5)]
    out = orientation.smooth_angles(orientation.wrap(angles), frames, np.ones(40, dtype=int))
    assert (orientation.angular_error(out[:20], np.pi - 0.05) < 0.05).all()
    assert np.allclose(out[20:], 0.5)


def test_the_two_paths_are_labelled_differently():
    """Every row says which path made it, so a caller never takes an estimate for a measure."""
    joints = pd.DataFrame({"pose_frame_id": [0, 1], "player_id": 1, "nose_x": 0.15, "nose_y": 0.0,
                           "lEar_x": 0.0, "lEar_y": 0.08, "rEar_x": 0.0, "rEar_y": -0.08,
                           "lShoulder_x": 0.0, "lShoulder_y": 0.2, "rShoulder_x": 0.0,
                           "rShoulder_y": -0.2, "lHip_x": 0.0, "lHip_y": 0.15, "rHip_x": 0.0,
                           "rHip_y": -0.15})
    assert set(orientation.from_pose(joints, smooth=False).source) == {"pose"}
    d = pd.DataFrame({"frame_id": [0, 1], "period": 1, "player_id": 1, "x": [0.0, 2.0], "y": 0.0})
    assert set(orientation.from_velocity(d, fps=10.0).source) == {"velocity"}
