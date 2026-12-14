"""rotations.py: quaternions as their smallest three, as they travel to a viewer."""
import numpy as np

from trackviz import rotations


def test_a_rotation_survives_its_smallest_three_to_seven_hundredths_of_a_degree():
    """Half a step on each of the three, and what that moves the largest, bound the turn."""
    q = np.random.default_rng(3).normal(size=(200_000, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    packed = rotations.pack(q)
    assert packed.shape == (200_000, 5) and packed.dtype == np.uint8
    dot = np.abs((rotations.unpack(packed) * q).sum(-1))
    assert np.degrees(2 * np.arccos(np.clip(dot, 0, 1))).max() < 0.07


def test_a_quaternion_and_its_negative_travel_as_the_same_bytes():
    q = np.random.default_rng(4).normal(size=(1000, 4))
    assert np.array_equal(rotations.pack(q), rotations.pack(-q))
