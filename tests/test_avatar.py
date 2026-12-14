"""avatar.py on MHR: the rig composed as Momentum composes it, the skin and its pose correctives
as MHR's own, the footballer's identity, the fit inside MHR's limits, and the bodies it fills,
grounds and plants."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mhr")

import roma  # noqa: E402
import torch  # noqa: E402

from trackviz import avatar, rotations  # noqa: E402
from trackviz.pose import JOINTS  # noqa: E402

pytestmark = pytest.mark.xdist_group("mhr")


@pytest.fixture(scope="module")
def av():
    return avatar.Avatar.build()


def _still(n: int, turn: np.ndarray | None = None) -> avatar.Motion:
    rotation = np.tile([0.0, 0.0, 0.0, 1.0], (n, len(avatar.BONES), 1))
    if turn is not None:
        rotation[:, 1:] = turn
    return avatar.Motion(rotation, np.zeros((n, 3)), np.zeros((n, len(avatar.PROPORTIONS))),
                         np.ones(n, bool))


def _bent(seed: int, n: int) -> np.ndarray:
    """(n, J - 1, 4) small random turns of every slot below the root, the twist chains about x."""
    rv = np.random.default_rng(seed).normal(0, 0.25, (n, len(avatar.BONES) - 1, 3))
    rv[:, -len(avatar.TWISTS):, 1:] = 0.0
    return roma.rotvec_to_unitquat(torch.as_tensor(rv)).numpy()


def _params(av, seed: int, n: int, at: tuple[float, float] = (0.0, 0.0)) -> torch.Tensor:
    """(n, 204) model parameters the fit may move, drawn inside MHR's own limits, the root on the
    pitch at `at` (metres) and turned any way about the vertical."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = av.lo.cpu(), av.hi.cpu()
    p = (lo + (hi - lo) * torch.rand(n, len(lo), generator=g)) * av.free.cpu()
    root = av.params.index("root_tx")
    p[:, root:root + 6] = 0.0
    p[:, av.params.index("root_tx")] = 10 * at[0]        # 10 cm a unit, MHR's x is the pitch's
    p[:, av.params.index("root_tz")] = -10 * at[1]       # MHR's z is the pitch's -y
    p[:, av.params.index("root_ry")] = 2 * np.pi * torch.rand(n, generator=g)
    return p.to(av.device)


def _joints(av, p: torch.Tensor) -> np.ndarray:
    """(B, 29, 3) the provider's joints where the fit's keypoints lie for parameters `p`."""
    kp = av._keypoints(p).cpu().numpy()
    joints = np.full((len(kp), len(JOINTS), 3), np.nan)
    for i, name in enumerate(avatar.COCO.values()):
        joints[:, JOINTS.index(name)] = kp[:, i]
    return joints


def test_the_rig_moves_as_momentum_moves_it(av):
    """forward() composes the joints as the page does (offset, pre-rotation, the slot's turn, twist
    joints from their chain) and puts every joint where pymomentum's own skeleton does."""
    p = _params(av, 0, 4, at=(12.0, -7.0))
    ours, theirs = av.forward(av._motion(p)), av._skeleton(p)
    assert torch.allclose(ours[..., :3, 3], theirs[..., :3, 3], atol=1e-5)
    assert torch.allclose(ours[..., :3, :3], theirs[..., :3, :3], atol=1e-5)


def test_the_correctives_are_mhrs_own(av):
    p = _params(av, 1, 3)
    assert torch.allclose(av.correctives(av._motion(p)), av._mhr_correctives(p), atol=1e-6)


def test_the_skin_with_exact_correctives_is_mhrs_own_up_to_the_weights_bytes(av):
    """The skin rounds each weight to 1/255, as the page receives it; with the exact correctives
    as its basis the body is MHR's own to within that rounding, at rest as on any pose."""
    p = _params(av, 2, 3)
    p[0] = 0.0
    motion = av._motion(p)
    exact = av.correctives(motion)
    drawn = av.with_correctives(exact).skin(replace(motion, correctives=np.eye(3)))
    off = (drawn - av._mhr_vertices(p)).norm(dim=-1)
    assert off.median() < 5e-4 and off.max() < 5e-3


def test_the_mesh_and_its_bind_are_the_footballer_at_rest(av):
    """The rest mesh is MHR's at IDENTITY, the fingers straight, and the rest poses are
    pymomentum's skeleton with every parameter at zero."""
    zero = torch.zeros(1, len(av.params), device=av.device)
    ident = torch.zeros(1, avatar.N_IDENTITY, device=av.device)
    ident[0, :len(avatar.IDENTITY)] = torch.tensor(avatar.IDENTITY, device=av.device)
    with torch.no_grad():
        mesh, skel = av.rig(ident, zero, None, apply_correctives=False)
    to = torch.tensor(avatar.TO_PITCH, dtype=torch.float32, device=av.device)
    assert torch.allclose(av.vertices, mesh[0] @ to / 100, atol=1e-5)
    assert torch.allclose(av.rest[:, :3, 3], skel[0, :, :3] @ to / 100, atol=1e-5)


def test_weights_travel_as_bytes_that_sum_to_one(av):
    steps = av.weight * avatar.WEIGHT_STEPS
    assert torch.allclose(steps, steps.round(), atol=1e-4)
    assert torch.allclose(av.weight.sum(1), torch.ones(len(av.weight), device=av.device))


def test_a_vertex_split_onto_an_edge_skins_and_corrects_as_that_point_of_it(av):
    """`split` adds a vertex 0.3 of the way along an edge of the left forearm: its correctives are
    the blend of the two ends' exactly, its weights travel as bytes that sum to one, and posed it
    lands within a millimetre of the blend of where the two ends go. An avatar splits once."""
    part = np.array([avatar.segment(n) for n in av.names])[av.index[:, 0].cpu().numpy()]
    faces = av.faces.cpu().numpy()
    a, b = faces[np.flatnonzero((part[faces] == "l_lowarm").all(1))[0], :2]
    mesh = (faces, av.uv.cpu().numpy(), av.face_uv.cpu().numpy())
    cut = av.split(np.array([[a, b]]), np.array([0.3]), *mesh)
    motion = av._motion(_params(av, 4, 3))
    exact = cut.correctives(motion)
    assert torch.allclose(exact[:, -1], torch.lerp(exact[:, a], exact[:, b], 0.3), atol=1e-7)
    steps = cut.weight[-1] * avatar.WEIGHT_STEPS
    assert torch.allclose(steps, steps.round(), atol=1e-4) and abs(cut.weight[-1].sum() - 1) < 1e-6
    drawn = cut.with_correctives(exact).skin(replace(motion, correctives=np.eye(3)))
    assert (drawn[:, -1] - torch.lerp(drawn[:, a], drawn[:, b], 0.3)).norm(dim=-1).max() < 1e-3
    with pytest.raises(ValueError):
        cut.split(np.array([[a, b]]), np.array([0.5]), *mesh)


def test_compressed_correctives_read_what_the_page_draws(av):
    """As many components as bodies: the float16 basis and int8 codes give back the exact
    correctives' body to under a millimetre."""
    motion = av._motion(_params(av, 3, 4))
    exact = av.correctives(motion)
    basis, codes, scale = avatar.compress(exact, 4)
    assert basis.dtype == np.float16 and codes.dtype == np.int8
    packed = av.with_correctives(torch.as_tensor(basis.astype(np.float32), device=av.device))
    drawn = packed.skin(replace(motion, correctives=codes * scale))
    truth = av.with_correctives(exact).skin(replace(motion, correctives=np.eye(4)))
    assert (drawn - truth).norm(dim=-1).max() < 1e-3


def test_the_fit_recovers_a_pose_it_generated(av):
    p = _params(av, 4, 3, at=(5.0, -2.0))
    # frames far apart, so the smoothness term does not pull three unrelated poses together
    fitted, residual = av.fit(_joints(av, p), np.zeros(3, int), np.array([0, 10, 20]))
    assert np.nanmedian(residual) < 0.01
    assert np.allclose(fitted.shift[:, :2], [5.0, -2.0], atol=0.05)


def test_the_fit_stays_inside_mhrs_limits(av):
    """Joints no body can reach still give a body MHR allows: the shin's twist and the toes inside
    their limits however the provider's points lie."""
    p = _params(av, 5, 2)
    joints = _joints(av, p)
    joints[:, JOINTS.index("lBigToe"), 2] += 0.3
    joints[:, JOINTS.index("lSmallToe"), 2] += 0.3
    params, _ = av.fit_parameters(joints, np.zeros(2, int), np.array([0, 10]))
    assert ((params >= av.lo - 1e-6) & (params <= av.hi + 1e-6)).all()


def test_a_joint_the_provider_marks_unsure_pulls_the_body_less(av):
    """Six poses, the left wrist 25 cm off on the first: marked unsure there, the body leaves it.
    Six, since the second pass's offset is a median over the rows, meant for a clip's thousands."""
    joints = _joints(av, _params(av, 6, 6))
    wrist = JOINTS.index("lWrist")
    joints[0, wrist, 2] += 0.25
    sure = np.full((6, len(JOINTS)), 0.1)
    unsure = sure.copy()
    unsure[0, wrist] = 1.0
    left = list(avatar.COCO.values()).index("lWrist")
    frames = 10 * np.arange(6)
    off = [av.fit(joints, np.zeros(6, int), frames, e)[1][0, left] for e in (sure, unsure)]
    assert off[1] > off[0] + 0.04


def test_quantize_rounds_the_bodies_as_the_viewer_reads_the_bytes(av):
    back, packed = avatar.quantize(_still(4, _bent(2, 4)))
    assert packed.shape == (4, len(avatar.BONES), 5)
    assert np.array_equal(back.rotation, rotations.unpack(packed))


def test_law_11_leaves_out_the_arm_below_the_armpit_only(av):
    counted = av.counted().cpu().numpy()
    part = np.array([avatar.segment(n) for n in av.names])[av.index[:, 0].cpu().numpy()]
    fore = np.isin(part, [f"{s}_{b}" for s in "lr" for b in ("lowarm", "wrist")])
    upper = part == "l_uparm"
    assert fore.any() and not counted[fore].any()
    assert counted[upper].any() and not counted[upper].all()
    assert counted[part == "c_head"].all()


def _swung(av, degrees: list[float], bone: str = "l_upleg", axis: tuple = (0.0, 1.0, 0.0)
           ) -> avatar.Motion:
    """A body at rest per angle, one bone turned that far about a pitch axis through its joint:
    by default the left leg from the hip across the body, towards the right leg, or away from
    it where the angle is negative."""
    rest = av.rest[av.names.index(bone), :3, :3].cpu().double()
    swing = roma.rotvec_to_rotmat(torch.tensor(np.radians(degrees)[:, None] * np.array(axis),
                                               dtype=torch.float64))
    motion = _still(len(degrees))
    motion.rotation[:, avatar.BONES.index(bone)] = roma.rotmat_to_unitquat(
        rest.T @ swing @ rest).numpy()
    return motion


def test_through_reads_a_leg_inside_the_other_and_nothing_where_they_are_apart(av):
    """The line that reads a body against itself, on cases whose answer is known. At rest, the
    ankles 36 cm apart, with the left leg swung 10 degrees out, with it swung 13 degrees in,
    half way to the right one, and with the left knee folded 150 degrees, heel to thigh,
    nothing passes through the other leg, and it reads 0 to under 2 mm in every band. Swung 25
    degrees in, the left ankle where the right one stands, a foot or a shin lies over 2 cm
    under the right leg's skin, and the thighs' top quarter, still apart, reads nothing."""
    apart = np.r_[av.through(_swung(av, [0.0, -10.0, 13.0])),
                  av.through(_swung(av, [150.0], "l_lowleg", (1.0, 0.0, 0.0)))]
    crossed = av.through(_swung(av, [25.0]))
    assert apart.shape == (4, len(avatar.LEG_BANDS)) and apart.max() < 0.002
    assert crossed[0, :2].max() > 0.02 and crossed[0, -1] < 0.002


def test_a_closed_surface_winds_once_round_a_point_inside_it_and_not_round_one_outside():
    """A tetrahedron with its faces outwards: it winds once round a point inside it, not at all
    round one a metre off, and once the other way with its faces turned inwards, as the skin of
    a knee folded through itself shows."""
    surface = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
    tri = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    points, body = torch.tensor([[0.2, 0.2, 0.2], [1.5, 1.5, 1.5]]), torch.zeros(2, dtype=int)
    turns = avatar._winding(points, surface, tri, body)
    assert turns.tolist() == pytest.approx([1.0, 0.0], abs=1e-5)
    assert avatar._winding(points, surface, tri.flip(1), body)[0].item() == pytest.approx(-1.0)


def _seen(av, motion: avatar.Motion) -> np.ndarray:
    """(B, 29, 3) the provider's joints where the fit's keypoints lie on the bodies of `motion`."""
    k = av._keypoint_model
    world = av.forward(motion)[:, k["carrier"]]
    carried = world[..., :3, 3] + (world[..., :3, :3] @ (k["local"] / 100)[..., None])[..., 0]
    kp = torch.where(k["is_joint"][None, :, None], world[..., :3, 3], carried).cpu().numpy()
    joints = np.full((len(kp), len(JOINTS), 3), np.nan)
    for i, name in enumerate(avatar.COCO.values()):
        joints[:, JOINTS.index(name)] = kp[:, i]
    return joints


def test_the_fit_keeps_a_leg_out_of_the_other_where_the_joints_cross(av, monkeypatch):
    """Joints read off a body whose left leg is swung 25 degrees in, its ankle where the right
    one stands, on three frames far apart. Fitted, no foot, shin or knee lies 2 cm under the
    other leg's skin, the bar of the line that reads a body against itself, with the keypoints
    a median under 5 cm from the joints; with the spheres that keep the legs apart switched off
    the fit follows the joints and the legs cross as given."""
    args = (_seen(av, _swung(av, [25.0, 25.0, 25.0])), np.zeros(3, int), np.array([0, 10, 20]))
    fitted, residual = av.fit(*args)
    assert av.through(fitted)[:, :3].max() < 0.02 and np.nanmedian(residual) < 0.05
    monkeypatch.setattr(avatar, "LEGS_APART", (0.0, 0.0))
    assert av.through(av.fit(*args)[0])[:, :3].max() > 0.02


def test_plant_takes_a_leg_out_of_the_other(av, monkeypatch):
    """One body standing for 12 frames with its left leg swung 25 degrees in, through the right
    one: planted, the legs are apart to under the line's 2 cm, by a turn inside the planting's
    cap; with the spheres switched off the planting leaves them crossed."""
    motion = av.ground(_swung(av, [25.0] * 12))
    assert av.through(av.plant(motion, 1)[0])[:, :3].max() < 0.02
    monkeypatch.setattr(avatar, "LEGS_APART", (0.0, 0.0))
    assert av.through(av.plant(motion, 1)[0])[:, :3].max() > 0.02


def test_the_stance_is_the_average_of_the_bodies_standing_still(av):
    posed = _still(3, _bent(6, 1).repeat(3, 0))
    stance = av.stance(posed, np.array([True, True, False]))
    assert np.allclose(np.abs((stance * posed.rotation[0, 1:]).sum(-1)), 1.0, atol=1e-6)


def test_motion_bridges_short_gaps_and_stands_the_rest_facing_where_told(av):
    """Player 0 is fitted on frames 0-2 and 6: frames 3-5 are a gap of three, bridged. Player 1 is
    never fitted: the stance on the tracked point, turned to face +y."""
    n_frames, frames = 8, np.array([0, 1, 2, 6])
    posed = _still(4, _bent(3, 4))
    stance = _bent(7, 1)[0]
    tracked = np.zeros((n_frames, 2, 2))
    tracked[:, 1] = [10.0, 5.0]
    facing = np.full((n_frames, 2), np.pi / 2)
    m = av.motion(posed, np.zeros(4, int), frames, tracked, facing, stance,
                  np.zeros((n_frames, 2, 2)))
    measured = m.measured.reshape(n_frames, 2)
    assert measured[:7, 0].all() and not measured[7, 0] and not measured[:, 1].any()
    shift = m.shift.reshape(n_frames, 2, 3)
    assert np.allclose(shift[:, 1, :2], [10.0, 5.0])
    assert np.allclose(m.rotation.reshape(n_frames, 2, -1, 4)[:, 1, 1:], stance)
    root = av.forward(m[np.arange(1, 2 * n_frames, 2)])[:, av.names.index("root"), :3, :3]
    forward = root @ av.rest[av.names.index("root"), :3, :3].T @ torch.tensor(
        [0.0, -1.0, 0.0], device=av.device)
    forward = forward / forward.norm(dim=-1, keepdim=True)
    # the body faces -y at rest, and it is told to face +y
    assert torch.allclose(forward, torch.tensor([0.0, 1.0, 0.0], device=av.device), atol=1e-4)


def test_a_slow_body_the_camera_loses_keeps_its_posture_then_fades_to_the_stance(av):
    """Player 0 is fitted on frame 0 alone, standing still, then never again: for the first half
    of HOLD_FRAMES it keeps that whole posture, and from HOLD_FRAMES on it stands in the stance.
    Player 1 is the same but running: it leaves the posture within BLEND_FRAMES."""
    n_frames, hold = avatar.HOLD_FRAMES + 10, avatar.HOLD_FRAMES
    seen = _still(2, _bent(11, 2))
    stance = _bent(12, 1)[0]
    velocity = np.zeros((n_frames, 2, 2))
    velocity[:, 1, 0] = 6.0
    m = av.motion(seen, np.array([0, 1]), np.zeros(2, int), np.zeros((n_frames, 2, 2)),
                  np.zeros((n_frames, 2)), stance, velocity)
    rot = m.rotation.reshape(n_frames, 2, -1, 4)
    same = lambda a, b: np.abs((a * b).sum(-1)).min()  # noqa: E731
    assert same(rot[hold // 2, 0], seen.rotation[0]) > 1 - 1e-9
    assert same(rot[hold, 0, 1:], stance) > 1 - 1e-9
    assert same(rot[avatar.BLEND_FRAMES + 1, 1], seen.rotation[1]) < 1 - 1e-6


def test_a_lent_row_leaves_the_measured_bodies_as_they_are_fitted_alone(av):
    """Six frames of one player, the last three with joints a measured body lends: the first
    three come out as a fit of those three alone gives them, to the bit, and only the lent rows
    are estimated."""
    joints = _joints(av, _params(av, 21, 6))
    player, frames = np.zeros(6, int), np.arange(6)
    lent = np.array([False, False, False, True, True, True])
    both, _ = av.fit_parameters(joints, player, frames, iterations=40, lent=lent)
    alone, _ = av.fit_parameters(joints[~lent], player[~lent], frames[~lent], iterations=40)
    assert torch.equal(both[:3], alone)
    plain, _ = av.fit_parameters(joints, player, frames, iterations=40)
    assert not torch.equal(plain[:3], alone)
    fitted, _ = av.fit(joints, player, frames, iterations=40, lent=lent)
    assert np.array_equal(fitted.measured, ~lent)


def test_motion_places_a_lent_row_as_it_is_fitted_and_keeps_it_estimated(av):
    """Player 0 runs: fitted on frames 0 and 1, lent a stride on 2 and 3. The lent rows are
    drawn as fitted, with no stance and no easing towards the measured frame, and stay
    estimated."""
    posed = replace(_still(4, _bent(3, 4)), measured=np.array([True, True, False, False]))
    velocity = np.full((4, 1, 2), 4.0)
    m = av.motion(posed, np.zeros(4, int), np.arange(4), np.zeros((4, 1, 2)), np.zeros((4, 1)),
                  _bent(7, 1)[0], velocity)
    assert np.array_equal(m.measured, posed.measured)
    assert np.array_equal(m.rotation, posed.rotation)


def test_a_measured_body_is_drawn_the_same_with_or_without_bodies_lent_beside_it(av):
    """Two players 5 m apart over 40 pose frames: player 0 measured on all of them, player 1 on
    frames 0-9 and 30-39 and with no pose between, a stretch longer than any gap bridged, which
    he runs through, so no posture is held over it. Built through viewer.data.avatars with that
    stretch lent a stride, and again with it standing in the stance, every measured body comes
    out the same to the bit as drawn: its rotations, its root, its lift, its pose correctives
    and its skinned vertices; and the lent rows are estimated, and turned otherwise than the
    stance."""
    from trackviz.viewer.data import avatars
    n_frames, gap = 40, np.arange(10, 30)
    own = np.r_[np.arange(n_frames), np.setdiff1d(np.arange(n_frames), gap)]
    who = np.r_[np.zeros(n_frames, int), np.ones(n_frames - len(gap), int)]
    seen = np.r_[_joints(av, _params(av, 31, n_frames)),
                 _joints(av, _params(av, 32, n_frames - len(gap), at=(5.0, 0.0)))]
    lent = _joints(av, _params(av, 33, len(gap), at=(5.0, 0.0)))
    tracked, running = np.zeros((n_frames, 2, 2)), np.zeros((n_frames, 2, 2))
    tracked[:, 1, 0], running[:, 1, 0] = 5.0, 4.0
    rest = (tracked, np.zeros((n_frames, 2)), running)

    def build(k, n, body, flags):
        return avatars(av, k, n, body, np.full((len(k), len(JOINTS)), 0.05), *rest, lent=flags)

    with_lent = build(np.r_[own, gap], np.r_[who, np.ones(len(gap), int)], np.r_[seen, lent],
                      np.r_[np.zeros(len(own), bool), np.ones(len(gap), bool)])
    alone = build(own, who, seen, np.zeros(len(own), bool))
    (a_av, a, *_), (b_av, b, *_) = with_lent, alone
    assert np.array_equal(a.measured, b.measured)
    rows = np.flatnonzero(a.measured)
    assert len(rows) == 2 * n_frames - len(gap)
    assert not a.measured.reshape(n_frames, 2)[gap, 1].any()
    for field in ("rotation", "shift", "lift", "correctives"):
        assert np.array_equal(getattr(a, field)[rows], getattr(b, field)[rows]), field
    assert torch.equal(a_av.skin(a[rows]), b_av.skin(b[rows]))
    lent_rows, stood = (m.rotation.reshape(n_frames, 2, -1, 4)[gap, 1] for m in (a, b))
    assert np.abs((lent_rows * stood).sum(-1)).min() < 1 - 1e-6


def test_an_estimated_body_that_runs_stands_in_the_stance_facing_as_told(av):
    """Player 0 is fitted on 30 frames running at 4 m/s; player 1 never is, has no row and runs as
    fast, facing +x: he stands in the typical stance, and his root faces +x."""
    n_frames = 30
    posed = _still(n_frames, _bent(8, n_frames))
    velocity = np.zeros((n_frames, 2, 2))
    velocity[..., 0] = 4.0
    tracked = np.zeros((n_frames, 2, 2))
    tracked[:, 1] = [10.0, 5.0]
    stance = _bent(9, 1)[0]
    m = av.motion(posed, np.zeros(n_frames, int), np.arange(n_frames), tracked,
                  np.zeros((n_frames, 2)), stance, velocity)
    rot = m.rotation.reshape(n_frames, 2, -1, 4)[:, 1]
    np.testing.assert_allclose(np.abs((rot[:, 1:] * stance).sum(-1)), 1.0, atol=1e-6)
    np.testing.assert_allclose(avatar._heading(rot[:, 0]), 0.0, atol=1e-6)


def _pair(shift: np.ndarray, measured: np.ndarray) -> avatar.Motion:
    n = len(shift)
    return avatar.Motion(np.tile([0.0, 0.0, 0.0, 1.0], (n, len(avatar.BONES), 1)), shift,
                         np.zeros((n, len(avatar.PROPORTIONS))), measured)


def _trunk_plan(av, motion: avatar.Motion) -> np.ndarray:
    part = np.array([avatar.segment(n) for n in av.names])[av.index[:, 0].cpu().numpy()]
    return av.skin(motion)[:, np.flatnonzero(np.isin(part, avatar.TRUNK)), :2].cpu().numpy()


def test_an_estimated_body_gives_way_to_a_measured_one_and_the_measured_stays(av):
    """Two bodies 0.1 m apart on one frame, the first measured: afterwards no vertex of the second's
    trunk lies inside the first's ground plan, and the first has not moved."""
    motion = _pair(np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]), np.array([True, False]))
    moved, largest = av.give_way(motion, 2)
    v = _trunk_plan(av, moved)
    from scipy.spatial import Delaunay
    assert (Delaunay(v[0]).find_simplex(v[1]) < 0).all()
    np.testing.assert_allclose(moved.shift[0], motion.shift[0])
    assert 0.1 < largest <= avatar.REACH_M


def test_two_measured_bodies_in_one_place_share_the_push_apart(av):
    """Two measured bodies 0.1 m apart on one frame: both move, as far each, in opposite ways, and
    afterwards neither trunk has a vertex inside the other's ground plan."""
    motion = _pair(np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]), np.array([True, True]))
    moved, largest = av.give_way(motion, 2)
    step = moved.shift[:, :2] - motion.shift[:, :2]
    np.testing.assert_allclose(step[0], -step[1], atol=1e-9)
    assert step[1, 0] > 0 and step[0, 0] < 0
    v = _trunk_plan(av, moved)
    from scipy.spatial import Delaunay
    assert (Delaunay(v[0]).find_simplex(v[1]) < 0).all()


def test_the_push_leaves_the_pushed_players_measured_frames_where_the_data_has_them(av):
    """Player 1 is estimated on frames 8-12, on top of the measured player 0, and measured far
    away on every other frame: the push moves the estimated frames and none of the measured."""
    n = 21
    measured = np.ones((n, 2), bool)
    measured[8:13, 1] = False
    shift = np.zeros((n, 2, 3))
    shift[:, 1, 0] = np.where(measured[:, 1], 5.0, 0.1)
    moved, largest = av.give_way(_pair(shift.reshape(-1, 3), measured.ravel()), 2)
    after = moved.shift.reshape(n, 2, 3)
    np.testing.assert_array_equal(after[measured[:, 1], 1], shift[measured[:, 1], 1])
    np.testing.assert_array_equal(after[:, 0], shift[:, 0])
    assert largest > 0.1 and abs(after[10, 1, 0] - 0.1) > 0.05


def test_ground_puts_the_lowest_boot_point_on_the_turf(av):
    motion = _still(2, _bent(4, 2))
    lifted = replace(motion, shift=np.array([[0.0, 0.0, 0.7], [3.0, 0.0, -0.4]]))
    low = av.skin(av.ground(lifted), boots=True)[..., 2].amin(1)
    assert torch.allclose(low, torch.zeros_like(low), atol=1e-4)


def test_a_body_whose_boots_are_off_the_turf_rests_on_what_lies_lowest_and_is_in_no_flight(av):
    """A body stands, is turned over about the pitch's x for four frames, its head lowest and its
    boots in the air, and stands again. Grounded, it rests on its lowest vertex, FLIGHT_SOLE_M
    under the turf at most, where a boot brought down to the turf would bury it; and those four
    frames with no boot in stance are no flight, since the body is supported."""
    motion = _pair(np.zeros((8, 3)), np.ones(8, bool))
    over = np.arange(2, 6)
    motion.rotation[over, 0] = [1.0, 0.0, 0.0, 0.0]
    for placed in (av.ground(motion), av.flight(motion, 1)):
        body = av.skin(placed)[..., 2].amin(1).cpu().numpy()
        boots = av.skin(placed, boots=True)[..., 2].amin(1).cpu().numpy()
        assert (boots[over] > 1.0).all()
        np.testing.assert_allclose(body[over], -avatar.FLIGHT_SOLE_M, atol=1e-4)
        np.testing.assert_allclose(np.delete(boots, over), 0.0, atol=1e-4)


def _glide(x: list[float], measured: np.ndarray | None = None) -> avatar.Motion:
    """One body standing still on straight legs whose root sits at `x` metres on each frame."""
    n = len(x)
    return _pair(np.c_[x, np.zeros(n), np.zeros(n)], np.ones(n, bool) if measured is None
                 else measured)


def test_a_flight_lifts_the_body_along_the_arc_its_length_gives(av):
    """A body stands for four frames, crosses 0.2 m a frame for three with neither boot still,
    and stands again: those three frames are a flight of 4/25 s from the last stance to the
    next, and its lowest boot point rides g/2 t (T - t) over the turf, 2.4, 3.1 and 2.4 cm."""
    x = [0, 0, 0, 0, 0.2, 0.4, 0.6, 0.8, 0.8, 0.8, 0.8, 0.8]
    flown = av.flight(_glide(x), 1)
    low = av.skin(flown, boots=True)[..., 2].amin(1).cpu().numpy()
    t = np.array([1, 2, 3]) / 25
    np.testing.assert_allclose(low[4:7], 9.81 / 2 * t * (4 / 25 - t), atol=1e-4)
    np.testing.assert_allclose(np.delete(low, [4, 5, 6]), 0.0, atol=1e-4)
    np.testing.assert_allclose(av.skin(av.ground(flown), boots=True)[..., 2].amin(1).cpu(), low,
                               atol=1e-4)


def test_a_body_that_never_stops_sliding_or_is_estimated_is_left_on_the_turf(av):
    """A body with no boot still for longer than FLIGHT_FRAMES is one the planting could not
    hold, not a flight; and an estimated body stands. Neither leaves the turf."""
    n = avatar.FLIGHT_FRAMES + 9                  # FLIGHT_FRAMES + 2 frames with no boot still
    x = np.r_[np.zeros(3), 0.2 * np.arange(1, n - 5), np.full(3, 0.2 * (n - 6))]
    for motion in (_glide(list(x)), _glide([0, 0, 0, 0, 0.2, 0.4, 0.6, 0.8, 0.8, 0.8],
                                           np.zeros(10, bool))):
        low = av.skin(av.flight(motion, 1), boots=True)[..., 2].amin(1)
        assert torch.allclose(low, torch.zeros_like(low), atol=1e-4)


def test_round_a_kick_the_legs_keep_more_of_their_speed_and_nothing_else_changes():
    """One player, 40 frames; his left big toe shoots forward for three frames round frame 20,
    his nose with it. Kept sharp round a kick at 20, the toe's fastest step is faster than
    under the plain filter, and the nose, no leg joint, is filtered as before."""
    frames, player = np.arange(40), np.zeros(40, int)
    joints = np.zeros((40, len(JOINTS), 3))
    burst = np.cumsum(np.where(np.abs(frames - 20) <= 1, 0.6, 0.0))
    for j in ("lBigToe", "nose"):
        joints[:, JOINTS.index(j), 0] = burst
    plain = avatar.smooth(joints, frames, player)
    sharp = avatar.smooth(joints, frames, player, avatar.strikes(frames, player, [(0, 20)]))
    toe, nose = JOINTS.index("lBigToe"), JOINTS.index("nose")
    fastest = lambda a: np.diff(a[:, toe, 0]).max()  # noqa: E731
    assert fastest(sharp) > 1.25 * fastest(plain)
    np.testing.assert_array_equal(sharp[:, nose], plain[:, nose])
    far = avatar.strikes(frames, player, [(0, 20)]) == 0
    assert far[:10].all() and np.array_equal(sharp[far], plain[far])


def test_a_row_whose_shoulders_collapse_is_no_rigid_body():
    """Five rows of one player with shoulders 40 cm apart and hips 30, the third with its
    shoulders 4 cm apart: that row is a seventh of a rigid body (0.1 / WIDTH_SHARE), the rest
    are whole."""
    joints = np.zeros((5, len(JOINTS), 3))
    joints[:, JOINTS.index("lShoulder"), 0], joints[:, JOINTS.index("lHip"), 0] = 0.4, 0.3
    joints[2, JOINTS.index("lShoulder"), 0] = 0.04
    whole = avatar.rigid(joints, np.zeros(5, int))
    np.testing.assert_allclose(whole, [1, 1, 0.1 / avatar.WIDTH_SHARE, 1, 1])


def test_a_frame_the_pose_cannot_resolve_is_held_to_its_neighbours(av, monkeypatch):
    """Nine frames of one still pose; on the fifth the provider's shoulders and hips come swapped
    and 4 cm apart, as for a keeper going to ground. Held, the fitted root on that frame stays
    within 10 degrees of the frame before; with the holding off (HELD 0, every row whole, no
    cap on the trunk's turn), it turns further."""
    p = _params(av, 7, 1).repeat(9, 1)
    joints = _joints(av, p)
    for a, b in (("lShoulder", "rShoulder"), ("lHip", "rHip")):
        i, j = JOINTS.index(a), JOINTS.index(b)
        middle = (joints[4, i] + joints[4, j]) / 2
        joints[4, i], joints[4, j] = (middle + 0.1 * (joints[4, j] - middle),
                                      middle + 0.1 * (joints[4, i] - middle))

    def turn() -> float:
        root = av.fit(joints, np.zeros(9, int), np.arange(9))[0].rotation[:, 0]
        return float(np.degrees(2 * np.arccos(min(abs((root[4] * root[3]).sum()), 1.0))))

    held = turn()
    monkeypatch.setattr(avatar, "HELD", 0.0)
    monkeypatch.setattr(avatar, "TRUNK_RAD", 10.0)
    monkeypatch.setattr(avatar, "rigid", lambda joints, player: np.ones(len(joints)))
    assert held < 10 and turn() > 2 * held


def test_plant_keeps_a_sliding_stance_foot_down_within_its_caps(av):
    """One body gliding at 0.5 m/s on still legs, feet on the turf: the pose file's sliding. The
    feet are planted, the root moves at most ROOT_CAP_M, and an estimated row is left alone."""
    n = 12
    measured = np.r_[np.ones(n - 1, bool), False]
    motion = av.ground(_pair(np.c_[0.02 * np.arange(n), np.zeros(n), np.zeros(n)], measured))
    planted, change = av.plant(motion, 1)
    assert change["slide_mean_after_m"] < change["slide_mean_before_m"] / 3
    assert change["root_max_m"] <= avatar.ROOT_CAP_M + 1e-6
    assert np.allclose(planted.rotation[-1], motion.rotation[-1], atol=1e-6)
    low = av.skin(planted, boots=True)[..., 2].amin(1)
    assert torch.allclose(low, torch.zeros_like(low), atol=1e-4)


def test_a_boot_is_its_foot_s_surface_with_a_sole_and_a_level_collar(av):
    """Each boot is cut from its own foot, the left one first: its upper BOOT_SKIN_M off the
    skin, its sole BOOT_SOLE_M under the lowest of the foot, its top level at BOOT_COLLAR_M over
    the ankle joint with the lip BOOT_RIM_M off the skin, and the points it stands on its hull's."""
    points, tris, source, hull = (x.cpu().numpy() for x in av.boots)
    skin = av.vertices.cpu().numpy()[source]
    off = np.linalg.norm(points - skin, axis=1)
    assert off.min() == pytest.approx(avatar.BOOT_RIM_M, abs=1e-4)
    assert np.median(off) == pytest.approx(avatar.BOOT_SKIN_M, abs=1e-4)
    part = np.array([avatar.segment(n) for n in av.names])[av.index[:, 0].cpu().numpy()][source]
    left = np.char.startswith(part, "l_")
    assert left[:left.sum()].all() and left.sum() == len(points) // 2
    for s, mine in (("l", left), ("r", ~left)):
        top = av.rest[av.names.index(f"{s}_talocrural"), 2, 3].item() + avatar.BOOT_COLLAR_M
        assert points[mine, 2].max() == pytest.approx(top, abs=1e-6)
        assert skin[mine, 2].min() - points[mine, 2].min() == pytest.approx(avatar.BOOT_SOLE_M,
                                                                              abs=1e-4)
    assert tris.max() < len(points) and len(np.unique(hull)) == len(hull) < len(points)


def test_the_mesh_splits_at_texture_seams_and_keeps_every_triangle(av):
    m = av.mesh()
    assert len(m["faces"]) == len(av.faces) + len(av.boots[1])
    assert m["faces"].max() < len(m["position"]) and len(m["uv"]) == len(m["position"])
    assert (m["weight"].astype(int).sum(1) == avatar.WEIGHT_STEPS).all()
    body = len(m["source"]) - len(av.boots[2])
    np.testing.assert_allclose(m["position"][:body], av.vertices.cpu().numpy()[m["source"][:body]],
                               atol=1e-6)
