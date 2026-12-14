"""vision.py: the field of view against the paper's formulas, and the occlusion geometry."""
import numpy as np
import pytest

from trackviz import vision


def _observer(speed=1.0, head=0.0):
    return vision.Vision(x=0.0, y=0.0, head_angle=head, speed=speed, pitch=(105.0, 68.0))


def test_grid_follows_the_matchs_own_pitch():
    """104, 105 and 106 m pitches must not all render on a 105 m grid."""
    for length in (104.0, 105.0, 106.0):
        v = vision.Vision(x=0, y=0, head_angle=0, speed=0, pitch=(length, 68.0))
        assert v.nx == round(length * vision.CELLS_PER_METRE)
        assert v.ny == round(68.0 * vision.CELLS_PER_METRE)


def test_field_of_view_is_a_normalised_wedge():
    fov = _observer().field_of_view()
    assert fov.min() >= 0.0 and np.isclose(fov.max(), 1.0)
    # nothing behind the observer: the wedge is 120 degrees, so 180 is dark
    v = _observer()
    behind = v.field_of_view()[:, : v.nx // 2 - 10]
    assert behind.max() == 0.0


def test_the_field_of_view_follows_formulas_1_to_3():
    """A ratio between two cells cancels the normalisation, so it pins both Gaussians."""
    v = _observer(speed=3.0)
    fov = v.field_of_view()
    c_r = min(vision.RADIAL_SPEED_GAIN * 3 + vision.RADIAL_SPEED_BASE, vision.RADIAL_SPEED_CAP)
    c_a = min(vision.ANGULAR_SPEED_GAIN * 3 + vision.ANGULAR_SPEED_BASE, vision.ANGULAR_SPEED_CAP)

    def formula(cell):
        x, y = v.gx[cell], v.gy[cell]
        return (np.exp(-c_r * (np.hypot(x, y) / vision.SIGMA_R_M) ** 2)
                * np.exp(-c_a * (np.arctan2(y, x) / vision.SIGMA_A_RAD) ** 2))

    near, far = (v.ny // 2, v.nx // 2 + 30), (v.ny // 2 + 20, v.nx // 2 + 60)
    assert np.isclose(fov[near] / fov[far], formula(near) / formula(far))


def test_vision_narrows_with_speed():
    """The whole point of the speed coefficients: a sprinting player sees less."""
    slow = _observer(speed=1.0).field_of_view().sum()
    fast = _observer(speed=9.0).field_of_view().sum()
    assert fast < slow


def test_angular_coefficient_follows_the_code_not_the_papers_typo():
    """Formula 13 prints 0.3, which saturates at 1 m/s and flattens the paper's own Figure 2."""
    assert vision.ANGULAR_SPEED_GAIN == 0.03
    at_1 = min(vision.ANGULAR_SPEED_GAIN * 1 + vision.ANGULAR_SPEED_BASE, vision.ANGULAR_SPEED_CAP)
    at_9 = min(vision.ANGULAR_SPEED_GAIN * 9 + vision.ANGULAR_SPEED_BASE, vision.ANGULAR_SPEED_CAP)
    assert at_1 < at_9, "cone width must still vary between 1 and 9 m/s"


def test_a_torso_seen_chest_on_hides_more_than_one_seen_side_on():
    """What the paper and the reference README describe, and the reference code inverts."""
    v = _observer()
    chest_on = 1.0 - v.occlusions(ox=[10.0], oy=[0.0], shoulder_angles=[np.pi])
    side_on = 1.0 - v.occlusions(ox=[10.0], oy=[0.0], shoulder_angles=[np.pi / 2])
    assert chest_on.sum() > side_on.sum()


def test_the_torso_is_the_papers_half_metre_by_thirty_centimetres():
    """Appendix A's 0.5 m of shoulders and 0.3 m of depth, not the reference code's 1.8 m: seen
    chest-on from 10 m, the torso subtends the angle between the lines of sight to its corners."""
    v = _observer()
    w, d = vision.HUMAN_WIDTH_M / 2, vision.HUMAN_DEPTH_M / 2
    expected = np.arctan2(w, 10.0 - d) + np.arctan2(w, 10.0 + d)
    got = v._apparent_width(np.array([10.0]), np.array([0.0]), np.array([np.pi]))[0]
    assert (vision.HUMAN_WIDTH_M, vision.HUMAN_DEPTH_M) == (0.5, 0.3)
    assert np.isclose(got, expected)


def test_occlusion_only_falls_behind_the_occluder():
    v = _observer()
    occ = v.occlusions(ox=[20.0], oy=[0.0], shoulder_angles=[np.pi / 2])
    assert occ.max() <= 1.0 and occ.min() >= 1.0 - vision.MAX_OCCLUSION_ALPHA - 1e-9
    in_front, in_shadow = v.sample(occ, 10.0, 0.0), v.sample(occ, 40.0, 0.0)
    assert in_front > in_shadow


def test_no_occluders_leaves_the_view_untouched():
    v = _observer()
    assert np.allclose(v.occlusions(ox=[], oy=[], shoulder_angles=[]), 1.0)


def test_sample_reads_the_surface_at_pitch_coordinates():
    v = _observer()
    fov = v.field_of_view()
    assert v.sample(fov, 5.0, 0.0) > v.sample(fov, -5.0, 0.0)


def test_at_evaluates_the_formulas_themselves():
    """Along the head the angular Gaussian is 1, so what is left is the radial one, exactly."""
    v = _observer(speed=3.0)
    d = np.array([2.0, 15.0, 40.0])
    c_r = min(vision.RADIAL_SPEED_GAIN * 3 + vision.RADIAL_SPEED_BASE, vision.RADIAL_SPEED_CAP)
    assert np.allclose(v.at(d, 0 * d, [], [], []), np.exp(-c_r * (d / vision.SIGMA_R_M) ** 2))
    assert v.at(np.array([[-5.0]]), np.array([[0.0]]), [], [], []).shape == (1, 1)


def test_at_hides_a_point_on_the_line_of_sight_behind_an_occluder():
    """However thin the shadow, the point on its axis loses max_occlusion_alpha; one in front loses
    nothing."""
    v = _observer()
    x, y = np.array([10.0, 40.0]), np.zeros(2)
    open_view = v.at(x, y, [], [], [])
    occluded = v.at(x, y, ox=[20.0], oy=[0.0], shoulder_angles=[np.pi / 2])
    assert np.allclose(occluded / open_view, [1.0, 1.0 - vision.MAX_OCCLUSION_ALPHA])


def _standing(head_pitch=0.0):
    return vision.Vision(x=0.0, y=0.0, head_angle=0.0, speed=1.0, pitch=(105.0, 68.0), eye_z=1.6,
                         head_pitch=head_pitch)


def test_a_height_puts_a_point_inside_or_outside_the_field_in_elevation():
    """From eyes 1.6 m up with the head level: 10 m ahead, 60 degrees over the horizon is
    1.6 + 10 tan 60 = 18.92 m up, and the turf lies 75 degrees under it 1.6 / tan 75 = 0.43 m
    ahead. Inside, a point keeps the plan's value."""
    v = _standing()
    x, z = np.array([10.0, 10.0, 0.45, 0.40]), np.array([18.8, 19.0, 0.0, 0.0])
    plan = v.at(x, 0 * x, [], [], [])
    assert (vision.VERTICAL_UP_DEG, vision.VERTICAL_DOWN_DEG) == (60.0, 75.0)
    assert (plan > 0).all()
    assert np.array_equal(v.at(x, 0 * x, [], [], [], z=z), plan * [1, 0, 1, 0])


def test_the_field_in_elevation_follows_the_heads_pitch():
    """A head 20 degrees up reaches 80 degrees over the horizon, 1.6 + 10 tan 80 = 58.3 m up at
    10 m, and loses the turf 55 degrees under it, nearer than 1.6 / tan 55 = 1.12 m."""
    v = _standing(np.deg2rad(20.0))
    x, z = np.array([10.0, 10.0, 1.2, 1.0]), np.array([58.0, 59.0, 0.0, 0.0])
    plan = v.at(x, 0 * x, [], [], [])
    assert np.array_equal(v.at(x, 0 * x, [], [], [], z=z), plan * [1, 0, 1, 0])


def test_with_no_height_the_map_is_the_plans_and_a_height_needs_the_eyes():
    x = np.array([0.2, 10.0])
    assert np.array_equal(_standing().at(x, 0 * x, [], [], []),
                          _observer().at(x, 0 * x, [], [], []))
    with pytest.raises(ValueError, match="eye_z"):
        _observer().at(x, 0 * x, [], [], [], z=0 * x)


@pytest.mark.parametrize("torso", [{}, {"human_width_m": 1.8, "human_depth_m": 0.9}])
def test_all_maps_of_a_frame_at_once_match_the_maps_one_at_a_time(torso):
    """frame_maps through torch, here on the CPU, against Vision.compute player by player."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-40, 40, 6), rng.uniform(-25, 25, 6)
    head, facing = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-np.pi, np.pi, 6)
    speed = rng.uniform(0, 7, 6)
    fast = vision.frame_maps(x, y, head, speed, facing, (105.0, 68.0), device="cpu", **torso)
    slow = vision.frame_maps(x, y, head, speed, facing, (105.0, 68.0), device="numpy", **torso)
    assert fast.shape == slow.shape == (6, 204, 315)
    assert np.abs(fast - slow).max() < 1e-4
