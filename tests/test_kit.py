"""kit.py: the region map over the avatar with its gloves, the cloth and the number boxes. The kits'
colours are test_kitcolours.py's."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mhr")

from trackviz import avatar, kit  # noqa: E402

pytestmark = pytest.mark.xdist_group("mhr")


@pytest.fixture(scope="module")
def av():
    return avatar.Avatar.build()


def test_every_region_meets_the_light_in_range():
    assert set(kit.SURFACE) == set(kit.REGIONS)
    for roughness, sheen in (*kit.SURFACE.values(), kit.NUMBER_SURFACE):
        assert 0 < roughness <= 1 and 0 <= sheen <= 1


def test_every_region_has_texels_and_the_boots_corner_is_boots(av):
    size = 256
    regions = kit.regions(av, size)
    assert regions.shape == (size, size) and regions.max() < len(kit.REGIONS)
    assert set(np.unique(regions)) == set(range(len(kit.REGIONS)))
    col, row = int(avatar.BOOT_UV[0] * size), int((1 - avatar.BOOT_UV[1]) * size)
    assert regions[row, col] == kit.REGIONS.index("boots")


def test_the_gloves_are_the_hands_and_the_forearm_up_to_the_cuff(av):
    """The gloves' three regions lie on the hands and the forearms only, left and right alike: a
    hand from the wrist joint (at most 2 cm up the forearm) to the fingertips (within 25 cm), the
    forearm up to GLOVE_CUFF_M above the wrist and the strap within STRAP_M; the palm faces the
    way the fingers close, the back of the hand the other way."""
    v = av.vertices.cpu().numpy().astype(float)
    part = kit._segments(av)[av.index[:, 0].cpu().numpy()]
    heads, palms = kit._heads(av), kit._palms(av)
    label = kit._label(v, part, heads, None, avatar.vertex_normals(v, av.faces.cpu().numpy()),
                       palms)[0]
    worn = {r: label == kit.REGIONS.index(r) for r in kit.GLOVES}
    glove = np.logical_or.reduce(list(worn.values()))
    assert set(part[glove]) == {"l_wrist", "r_wrist", "l_lowarm", "r_lowarm"}
    normal = avatar.vertex_normals(v, av.faces.cpu().numpy())
    for side in "lr":
        a, b = heads[f"{side}_lowarm"], heads[f"{side}_wrist"]
        down = (b - a) / np.linalg.norm(b - a)
        hand = glove & (part == f"{side}_wrist")
        along = (v[hand] - b) @ down
        assert along.min() > -0.02 and along.max() < 0.25
        up = (v[glove & (part == f"{side}_lowarm")] - b) @ -down
        assert up.max() < kit.GLOVE_CUFF_M
        strap = (v[worn["strap"] & (part == f"{side}_lowarm")] - b) @ -down
        assert len(strap) and strap.min() >= kit.STRAP_M[0] and strap.max() < kit.STRAP_M[1]
        facing = normal @ palms[side]
        assert (facing[worn["palm"] & hand] > kit.PALM_COS).all()
        assert (facing[worn["gloves"] & hand] <= kit.PALM_COS).all()


def test_no_triangle_of_the_body_reaches_the_boots_block(av):
    """The block `regions` paints as boots, 16 texels square at 1024, lies where MHR's texture
    coordinates put no triangle, so no part of the body takes the boots' colour."""
    import PIL.Image
    import PIL.ImageDraw
    size = 1024
    uv = av.uv.cpu().numpy()[av.face_uv.cpu().numpy()]
    image = PIL.Image.new("L", (size, size), 0)
    draw = PIL.ImageDraw.Draw(image)
    for t in uv:
        draw.polygon([(u * size, (1 - v) * size) for u, v in t], fill=255)
    bx, by = int(avatar.BOOT_UV[0] * size), int((1 - avatar.BOOT_UV[1]) * size)
    assert not np.asarray(image)[max(by - 8, 0):by + 8, max(bx - 8, 0):bx + 8].any()


@pytest.fixture(scope="module")
def dressed(av):
    return kit.dress(av)


def _hems(av, body):
    """kit's hems read on `body`, a cut avatar: which vertices each may cut and how far each
    sits from its plane, with the bare avatar's joints."""
    part = kit._segments(body)[body.index[:, 0].cpu().numpy()]
    return kit._hems(body, part, kit._heads(av))


def test_the_cloth_ends_on_each_hem_plane_and_the_mesh_stays_closed(av, dressed):
    """No triangle of a hem's bone (or of the trunk, for the shirt's) has corners on both sides of
    its plane, every vertex the cut puts on the garment's edge lies on it, and with the cut's
    copies of a point taken as one the dressed mesh has as many open edges as MHR's."""
    n = len(av.vertices)
    added = np.arange(len(dressed.vertices)) >= n
    edge = added & ((np.arange(len(dressed.vertices)) - n) % 4 == 0)
    faces = dressed.faces.cpu().numpy()
    for on, g, _, _ in _hems(av, dressed):
        corners = g[faces[on[faces].all(1)]]
        assert not ((corners.min(1) < -1e-5) & (corners.max(1) > 1e-5)).any()
        assert (on & edge).any() and np.abs(g[on & edge]).max() < 1e-5

    def open_edges(v, f):
        _, merged = np.unique(np.round(v, 6), axis=0, return_inverse=True)
        f = merged.ravel()[f]
        e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)
        _, count = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)
        return int((count == 1).sum())

    assert open_edges(dressed.vertices.cpu().numpy(), faces) == open_edges(
        av.vertices.cpu().numpy(), av.faces.cpu().numpy())


def test_every_rim_faces_away_from_its_garment(av, dressed):
    """A hem's rim runs from the garment's edge in to what continues and faces the way the garment
    ends (down the arm, down the leg, down from the shirt, up the forearm from a keeper's glove),
    none of its triangles folded back; a cuff's rim opens on a body that wears the gloves."""
    n = len(av.vertices)
    v, f = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
    v = v + kit.gloves(dressed)[0]
    rim = f[((f >= n) & np.isin((f - n) % 4, (1, 2))).all(1)]
    pair = dressed.added[0].cpu().numpy()
    normal = np.cross(v[rim[:, 1]] - v[rim[:, 0]], v[rim[:, 2]] - v[rim[:, 0]])
    part = kit._segments(av)[av.index[:, 0].cpu().numpy()]
    for on, _, away, _ in kit._hems(av, part, kit._heads(av)):
        mine = on[pair[rim[:, 0] - n, 0]]
        assert mine.any() and (normal[mine] @ away > 0).all()


def test_the_knit_falls_on_the_cloth_and_not_on_the_rims(av, dressed):
    """The viewer fades the knit out as a triangle's texture area per square metre of body falls
    from 0.02 to 0.005 (page.html, kitMaterial): a hem's rim has none, and every triangle of the
    shirt, the shorts and the socks has more than 0.02, so it wears the whole knit."""
    n, size = len(av.vertices), 1024
    v, f = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
    uv = dressed.uv.cpu().numpy().astype(float)[dressed.face_uv.cpu().numpy()]
    e = uv[:, 1:] - uv[:, :1]
    texture = np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) / 2
    body = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    rim = ((f >= n) & np.isin((f - n) % 4, (1, 2))).all(1)
    centre = np.clip((uv.mean(1) * [1, -1] + [0, 1]) * size, 0, size - 1).astype(int)
    region = kit.regions(dressed, size)[centre[:, 1], centre[:, 0]]
    cloth = np.isin(region, [kit.REGIONS.index(r) for r in ("shirt", "shorts", "socks")])
    assert rim.any() and texture[rim].max() == 0
    assert (texture / np.maximum(body, 1e-12))[cloth & ~rim & (body > 1e-8)].min() > 0.02


def test_each_side_of_a_cut_reads_its_own_colour(av, dressed):
    """Where `dress` cut a hem the texture's hem lies on the cut: a triangle on the garment's side
    reads the garment (or its trim) and one beyond reads what continues, skin below a sleeve or a
    shorts leg, the shorts below the shirt, wherever its middle is 1.5 texels or more from the cut;
    the rim reads the garment."""
    size, trim = 1024, kit.REGIONS.index("trim")
    regions = kit.regions(dressed, size)
    n = len(av.vertices)
    part = kit._segments(av)[av.index[:, 0].cpu().numpy()]
    label, _, _ = kit._label(av.vertices.cpu().numpy(), part, kit._heads(av))
    pair = dressed.added[0].cpu().numpy()
    faces, face_uv = dressed.faces.cpu().numpy(), dressed.face_uv.cpu().numpy()
    uv = dressed.uv.cpu().numpy().astype(float) * size

    def read(p):
        return regions[int(np.clip(size - p[1], 0, size - 1)), int(np.clip(p[0], 0, size - 1))]

    checked = 0
    for f in np.flatnonzero((faces >= n).any(1)):
        k, at = faces[f] - n, uv[face_uv[f]]
        cut = np.flatnonzero(k >= 0)
        role, garment, beyond = k[cut[0]] % 4, *label[pair[k[cut[0]]]]
        if role in (1, 2):
            assert all(read(at[c]) in (garment, trim) for c in cut)
            continue
        if len(cut) < 2:
            continue
        a, d = at[cut[0]], at[cut[1]] - at[cut[0]]
        mid = at.mean(0) - a
        if abs(d[0] * mid[1] - d[1] * mid[0]) / max(np.linalg.norm(d), 1e-12) >= 1.5:
            assert read(at.mean(0)) in ((garment, trim) if role == 0 else (beyond,))
            checked += 1
    assert checked > 100


def test_the_collar_hugs_the_neck(av, dressed):
    """The mesh is not cut at the collar, so the shirt meets the bare neck with no step: where a
    triangle joins the two, the shirt's corners stand off the skin by under 1.5 mm."""
    v = av.vertices.cpu().numpy()
    part = kit._segments(av)[av.index[:, 0].cpu().numpy()]
    label, _, _ = kit._label(v, part, kit._heads(av))
    faces = av.faces.cpu().numpy()
    skin, shirt = kit.REGIONS.index("skin"), kit.REGIONS.index("shirt")
    neck = np.isin(part, ("c_neck", "c_head")) & (label == skin)
    meet = faces[(label[faces] == shirt).any(1) & neck[faces].any(1)]
    ring = np.unique(meet[label[meet] == shirt])
    shift = dressed.vertices.cpu().numpy()[ring] - v[ring]
    outward = (shift * avatar.vertex_normals(v, faces)[ring]).sum(1)
    assert len(ring) > 20 and outward.max() < 1.5e-3


def test_dressing_moves_only_the_cloth_outwards_and_keeps_the_rig(av, dressed):
    import torch
    v = av.vertices.cpu().numpy()
    shift = dressed.vertices.cpu().numpy()[:len(v)] - v
    part = np.array([avatar.segment(n) for n in av.names])[av.index[:, 0].cpu().numpy()]
    rest = av.rest[:, :3, 3].cpu().numpy()
    label, _, _ = kit._label(v, part, {n: rest[i] for i, n in enumerate(av.names)})
    cloth = np.isin(label, [kit.REGIONS.index("shirt"), kit.REGIONS.index("shorts")])
    outward = (shift * avatar.vertex_normals(v, av.faces.cpu().numpy())).sum(1)
    bare = np.isin(label, [kit.REGIONS.index(r) for r in ("skin", *kit.GLOVES)])
    assert np.abs(shift[bare]).max() == 0          # the gloves' volume is `gloves`', per body
    assert np.median(outward[cloth]) > kit.SHIRT_OFF_M[0] / 2
    assert torch.equal(dressed.rest, av.rest) and dressed.boots is av.boots


def test_a_keepers_glove_stands_off_the_hand_and_ends_on_its_cuff(av, dressed):
    """The gloves move only their own vertices and the cuff's cut, by whole steps that fit an int8;
    they stand off the skin by about BACK_M on the back and fingers, PALM_M on the palm and
    CUFF_OFF_M on the cuff (medians within 1 mm, the blend between them spreading the rest); the
    cuff's edge stays on its plane within a step; the fingertips reach past the bare ones; and the
    gloved normals are unit where the gloves change the surface and zero elsewhere."""
    offset, normal = kit.gloves(dressed)
    v, f = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
    pair = dressed.added[0].cpu().numpy()
    n = len(v) - len(pair)
    part = kit._segments(dressed)[dressed.index[:, 0].cpu().numpy()]
    heads = kit._heads(dressed)
    label = kit._label(v[:n], part[:n], heads, None, avatar.vertex_normals(v, f)[:n],
                       kit._palms(dressed))[0]
    steps = offset / kit.GLOVE_STEP_M
    assert np.allclose(steps, np.rint(steps), atol=1e-6) and np.abs(steps).max() <= 127
    glove = np.isin(label, [kit.REGIONS.index(r) for r in kit.GLOVES])
    assert not offset[:n][~glove].any()
    out = (offset * avatar.vertex_normals(v, f)).sum(1)[:n]
    hand = np.isin(part[:n], ("l_wrist", "r_wrist"))
    for region, where, thickness in (("gloves", hand, kit.BACK_M), ("palm", hand, kit.PALM_M),
                                     ("gloves", ~hand, kit.CUFF_OFF_M)):
        sel = (label == kit.REGIONS.index(region)) & where
        assert abs(np.median(out[sel]) - thickness) < 1e-3, region
    for on, _, plane, garment in kit._hems(dressed, part, heads):
        if kit.REGIONS[garment] in kit.GLOVES:
            edge = on & (np.arange(len(v)) >= n) & ((np.arange(len(v)) - n) % 4 == 0)
            assert edge.any() and np.abs(offset[edge] @ plane).max() <= kit.GLOVE_STEP_M
    for side in "lr":
        b = heads[f"{side}_wrist"]
        down = (heads[f"{side}_middle3"] - b) / np.linalg.norm(heads[f"{side}_middle3"] - b)
        own = np.flatnonzero(part == f"{side}_wrist")
        assert ((v[own] + offset[own] - b) @ down).max() > ((v[own] - b) @ down).max() + 0.003
    set_ = np.abs(normal).sum(1) > 0
    assert np.allclose(np.linalg.norm(normal[set_], axis=1), 1, atol=1e-6)
    assert set_[:n][glove].all() and not set_[:n][~glove].any()


def test_gloves_need_the_mesh_cut_at_the_cuffs(av):
    with pytest.raises(ValueError, match="dressed avatar"):
        kit.gloves(av)


def test_the_number_boxes_hang_below_the_base_of_the_neck(av):
    boxes = kit.numbers(av)
    neck = av.rest[av.names.index("c_neck"), 2, 3].item()
    for name, (top, height) in (("back", kit.NUMBER_BACK), ("chest", kit.NUMBER_CHEST)):
        x, z, h = boxes[name]
        assert h == height and np.isclose(z + h / 2, neck - top)
