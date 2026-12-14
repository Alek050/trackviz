"""Kits for the avatars: which part of the body each garment covers, how its cloth stands off the
skin (`dress`), and how each part meets the light (SURFACE, its roughness and sheen).

The garments are baked into a texture over the avatar's own texture coordinates, texel by texel.
Each texel is traced back to its point on the body at rest and to the bone that moves it most
there, and each hem is a plane across that bone, so the hems come out straight whatever the mesh's
triangles do. The texture holds a region per texel (REGIONS), and the viewer paints each region in
a team's colours: one texture serves every kit. The trims are a region of their own, the ribbed
bands at the collar, the cuffs, the shorts' hems and the socks' tops. A goalkeeper's gloves are
three (GLOVES): the padded back and fingers, the latex palm and the strap wrapped across the wrist,
over the hand and the forearm up to the glove's cuff; an outfield player's are bare skin. A kit with
more than the match sheet gives (stripes, panels) is another painting of the same regions, or a
texture of its own on the same coordinates, with no change here. The shirt number is not in the
texture, since the texture splits the back down the spine: the viewer projects it onto the back
and the chest from the boxes `numbers` gives.

The mesh is cut along the hems the cloth ends on, the sleeves', the shorts legs' and the shirt's
at the waist, and along the gloves' cuffs, so the cloth that stands off the skin ends on the same
plane as its colour, straight, with a rim under it as a real hem has, where MHR's triangles would
leave it ragged. Every player shares one mesh, so the gloves' volume is not in it: `gloves` gives
the offset each vertex takes on a body that wears them, which the viewer adds for the goalkeepers.

The hems, how far the cloth and the gloves stand off the skin and how each part meets the light are
chosen by eye under the viewer's lights, as a kit maker would cut them. Shorts reach above the knee
and sleeves mid upper arm, as shorter read as compression wear. The shirt, shorts and socks are
knit, with the soft sheen cloth has at grazing angles; the mannequin's skin is smooth and without
it, the boots a smooth synthetic, the number printed vinyl, smoother than the shirt, the gloves'
latex palm the most matte of all and their strap an elastic with a little sheen.

The colours each region is painted in, the match sheet's and the goalkeepers' chosen per match,
are `trackviz.kitcolours`'s.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import PIL.Image
import PIL.ImageDraw
import torch
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from .avatar import BONES, BOOT_UV, PROPORTIONS, Avatar, Motion, segment, vertex_normals

REGIONS = ("skin", "shirt", "shorts", "socks", "boots", "trim", "gloves", "palm", "strap")
GLOVES = ("gloves", "palm", "strap")
TORSO = ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "l_clavicle", "r_clavicle")
# Where each hem crosses its bone (0 at the joint above, 1 at the one below), the waist above the
# hips and the collar's drop per metre towards the chest.
SLEEVE_END, SHORTS_END, SOCKS_START, WAIST_M, NECK_SLOPE = 0.5, 0.62, 0.10, 0.06, 0.5
# The trims, in the number's colour, as a kit's ribbed edges are: the collar's band, the sleeves'
# cuffs, the shorts' hems and the socks' top band, each this wide in metres.
COLLAR_M, CUFF_M, HEM_M, SOCK_BAND_M = 0.022, 0.03, 0.02, 0.035
# How far cloth stands off the skin, at its top and at its hem, and the Taubin smoothing (λ, μ,
# passes) that washes the body's relief out of it without shrinking it.
SHIRT_OFF_M, SHORTS_OFF_M, SOCKS_OFF_M = (0.010, 0.022), (0.015, 0.035), 0.003
TAUBIN = (0.5, -0.53, 20)
# Within RAMP_M of a hem the cloth moves only along its plane, so the cut keeps to the texture's
# hem; a hem's rim samples NUDGE_UV inside the garment, 2 texels at the 1024 `regions` bakes, so
# filtering the full texture never mixes in the skin (the viewer's coarser mipmaps do).
RAMP_M, NUDGE_UV = 0.05, 2 / 1024
NUMBER_BACK = (0.07, 0.25)     # top edge below the base of the neck, and height, in metres
NUMBER_CHEST = (0.12, 0.09)
# A keeper's glove, by eye against one in close-up: the cuff GLOVE_CUFF_M up the forearm from the
# wrist joint, the strap between STRAP_M, the latex palm where a hand's normal leans palmwards past
# PALM_COS; it stands off the bare hand (a finger some 8 mm in radius on MHR's) by BACK_M on the
# back and fingers, PALM_M on the palm and CUFF_OFF_M on the cuff, blended over GLOVE_BLEND passes,
# and travels to the viewer in steps of GLOVE_STEP_M, an int8 per coordinate.
GLOVE_CUFF_M, STRAP_M, PALM_COS = 0.09, (0.025, 0.055), 0.35
BACK_M, PALM_M, CUFF_OFF_M, GLOVE_BLEND = 0.006, 0.005, 0.004, 8
GLOVE_STEP_M = 0.00025
SURFACE = {"skin": (0.55, 0.0), "shirt": (0.85, 0.35), "shorts": (0.75, 0.3),
           "socks": (0.9, 0.3), "boots": (0.45, 0.0), "trim": (0.9, 0.25), "gloves": (0.7, 0.1),
           "palm": (0.95, 0.0), "strap": (0.6, 0.3)}
NUMBER_SURFACE = (0.45, 0.0)


def regions(avatar: Avatar, size: int = 1024) -> np.ndarray:
    """(size, size) uint8, the index into REGIONS of every texel, row 0 at the top (v = 1).

    Texels no triangle covers take their nearest covered neighbour's region, so filtering the
    full texture near a seam never mixes in a colour that is not there (coarser mipmap levels
    average across it); BOOT_UV's corner is boots.
    """
    vertices, faces = avatar.vertices.cpu().numpy(), avatar.faces.cpu().numpy()
    uv = avatar.uv.cpu().numpy()[avatar.face_uv.cpu().numpy()]              # (F, 3, 2)
    corners = np.stack([uv[..., 0] * size, (1 - uv[..., 1]) * size], -1)
    ids = PIL.Image.new("I", (size, size), -1)
    draw = PIL.ImageDraw.Draw(ids)
    e = corners[:, 1:] - corners[:, :1]
    # a triangle with no area on the texture (a hem's rim) covers no texel of its own
    for f in np.flatnonzero(np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) > 1e-9):
        draw.polygon([tuple(p) for p in corners[f]], fill=int(f))
    face = np.asarray(ids, dtype=np.int64)
    covered = face >= 0
    ty, tx = np.nonzero(covered)
    f = face[ty, tx]
    bary = _barycentric(corners[f], np.stack([tx + 0.5, ty + 0.5], -1))
    point = np.einsum("tc,tcd->td", bary, vertices[faces[f]])
    normal = np.einsum("tc,tcd->td", bary, vertex_normals(vertices, faces)[faces[f]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    weights = np.zeros((len(vertices), len(avatar.names)), np.float32)
    np.put_along_axis(weights, avatar.index.cpu().numpy(), avatar.weight.cpu().numpy(), 1)
    part = _segments(avatar)[np.einsum("tc,tcj->tj", bary, weights[faces[f]]).argmax(1)]
    heads = _heads(avatar)
    # the collar's band runs a set width from the bare neck's texels, dense enough for a smooth edge
    bare, _, _ = _label(point, part, heads)
    neck = point[np.isin(part, ("c_neck", "c_head")) & (bare == REGIONS.index("skin"))]
    label, _, trim = _label(point, part, heads, neck, normal, _palms(avatar))
    label = np.where(trim, REGIONS.index("trim"), label)

    out = np.zeros((size, size), np.uint8)
    out[ty, tx] = label
    _, (ny, nx) = ndimage.distance_transform_edt(~covered, return_indices=True)
    out = out[ny, nx]
    bx, by = int(BOOT_UV[0] * size), int((1 - BOOT_UV[1]) * size)
    out[max(by - 8, 0):by + 8, max(bx - 8, 0):bx + 8] = REGIONS.index("boots")
    return out


def dress(avatar: Avatar) -> Avatar:
    """The avatar in its kit: shirt and shorts stand off the skin as cloth does.

    Each vertex takes the region the texture's rule gives it (`regions`), read with the bone that
    moves it most. The mesh is cut along the hems first (`_cut`). The cloth's relief is washed out,
    Taubin passes on the cloth's vertices only, so no muscle shows through; then the cloth stands
    off along the normals, looser towards each hem (SHIRT_OFF_M, SHORTS_OFF_M) and snug at the
    collar, which the mesh is not cut along, and the socks just off the skin. Near a hem the cloth
    moves only along its plane (RAMP_M), so each hem's cut stays on it and its rim opens between
    the cloth's edge and the skin. The rest is MHR's, as the bare avatar has it: the skinning, the
    keypoints the fit reads and the boots, and whatever is read off the body as drawn (the offside
    line, the touches) reads this one.
    """
    part = _segments(avatar)[avatar.index[:, 0].cpu().numpy()]
    heads = _heads(avatar)
    label, flare, _ = _label(avatar.vertices.cpu().numpy().astype(float), part, heads)
    hems = _hems(avatar, part, heads)
    cut = _cut(avatar, label, hems)
    n = len(avatar.vertices)
    pair, share = (x.cpu().numpy() for x in cut.added)
    role = np.arange(len(pair)) % 4
    side = np.where(role < 2, pair[:, 0], pair[:, 1])
    label = np.r_[label, label[side]]
    flare = np.r_[flare, np.where(role < 2, 1.0, flare[side])]
    hems = [(np.r_[on, on[pair].all(1)], np.r_[g, (1 - share) * g[pair[:, 0]]
                                                 + share * g[pair[:, 1]]], normal, garment)
            for on, g, normal, garment in hems]
    v, faces = cut.vertices.cpu().numpy().astype(float), cut.faces.cpu().numpy()
    snug = _snug(v, faces, label, part)
    cloth = np.isin(label, [REGIONS.index("shirt"), REGIONS.index("shorts")])
    v = _taubin(v, _neighbour_mean(faces, len(v)), cloth & (np.arange(len(v)) < n), hems, snug)
    off = np.zeros(len(v))
    for region, (top, hem) in (("shirt", SHIRT_OFF_M), ("shorts", SHORTS_OFF_M)):
        on = label == REGIONS.index(region)
        off[on] = top + (hem - top) * flare[on]
    off *= snug
    off[label == REGIONS.index("socks")] = SOCKS_OFF_M
    normals = vertex_normals(v, faces)
    step = normals * off[:, None]
    added = n + np.arange(len(pair))
    edge, beyond = added[role == 0], added[role == 3]
    way = _rim_ways(faces, normals, edge, beyond, hems, n)
    step[edge], step[beyond] = way * off[edge, None], way * off[beyond, None]
    step[added[role == 1]], step[added[role == 2]] = step[edge], step[beyond]
    v = v + _along_hems(step, hems)
    return replace(cut, vertices=torch.as_tensor(v, dtype=avatar.vertices.dtype,
                                                 device=avatar.device))


def gloves(dressed: Avatar) -> tuple[np.ndarray, np.ndarray]:
    """What a goalkeeper's gloves add to the dressed avatar (`dress`), which the viewer adds to a
    body that wears them: (V, 3) each vertex's offset at rest in metres, in steps of GLOVE_STEP_M
    as the viewer takes them, and (V, 3) the gloved surface's unit normal, zero where the gloves
    change nothing.

    The glove covers the hand and the forearm up to its cuff (`_label`). Its relief is washed out
    by TAUBIN's passes, as the cloth's is, so no knuckle or nail shows through; then it stands off
    along the washed surface's normals by BACK_M on the back and the fingers, PALM_M on the palm and
    CUFF_OFF_M on the cuff, blended so no step shows, a fingertip's offset carrying the glove past
    the finger. The cuff ends on the plane `dress` cut it along: its edge moves only along that
    plane, and the cut's rim opens into the cuff's lip, flat on an outfield body. Law 11 does not
    count the hands (`Avatar.counted`), and a ball a goalkeeper holds is set against the body
    without them, their BACK_M at most inside the glove, so the gloves are the viewer's alone.
    """
    if dressed.added is None:
        raise ValueError("gloves fit the dressed avatar, whose mesh `dress` cut at the cuffs")
    v, faces = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
    pair = dressed.added[0].cpu().numpy()
    n = len(v) - len(pair)
    role = np.r_[np.full(n, -1), np.arange(len(pair)) % 4]
    part = _segments(dressed)[dressed.index[:, 0].cpu().numpy()]
    heads = _heads(dressed)
    label, _, _ = _label(v[:n], part[:n], heads, None, vertex_normals(v, faces)[:n],
                         _palms(dressed))
    label = np.r_[label, label[np.where(role[n:] < 2, pair[:, 0], pair[:, 1])]]
    glove = np.isin(label, [REGIONS.index(r) for r in GLOVES])
    cuff_cut = np.r_[np.zeros(n, bool), glove[pair[:, 0]]]
    hems = [h for h in _hems(dressed, part, heads) if REGIONS[h[3]] in GLOVES]

    hand = np.isin(part, ("l_wrist", "r_wrist"))
    off = np.where(label == REGIONS.index("palm"), PALM_M, np.where(hand, BACK_M, CUFF_OFF_M))
    moving = glove & (role <= 0)
    near = _neighbour_mean(faces, len(v))
    within = near[moving][:, moving]
    reach = within.sum(1).A1
    for _ in range(GLOVE_BLEND):
        off[moving] = np.where(reach > 0, within @ off[moving] / np.maximum(reach, 1e-12),
                               off[moving])
    washed = _taubin(v, near, moving, hems, np.ones(len(v)))
    step = _along_hems(washed - v + vertex_normals(washed, faces) * off[:, None], hems)
    step[~moving] = 0.0
    step[role == 1] = step[np.flatnonzero(role == 1) - 1]
    q = np.rint(step / GLOVE_STEP_M)
    if np.abs(q).max() > 127:
        raise ValueError(f"a glove's offset of {np.abs(step).max() * 1000:.1f} mm does not fit "
                         f"an int8 in steps of {GLOVE_STEP_M * 1000:g} mm")
    step = q * GLOVE_STEP_M
    normal = np.where((glove | cuff_cut)[:, None], vertex_normals(v + step, faces), 0.0)
    return step, normal


def _snug(v: np.ndarray, faces: np.ndarray, label: np.ndarray, part: np.ndarray) -> np.ndarray:
    """(V,) how much of its smoothing and its stand-off each vertex takes: all, but for a snug
    collar, none on the shirt's edge at the bare neck, rising to all at COLLAR_M from it. `part`
    covers MHR's own vertices, the first of `v`."""
    neck = np.zeros(len(v), bool)
    neck[:len(part)] = np.isin(part, ("c_neck", "c_head")) & (label[:len(part)]
                                                              == REGIONS.index("skin"))
    shirt = label == REGIONS.index("shirt")
    touch = faces[neck[faces].any(1)]
    out = np.ones(len(v))
    near = cKDTree(v[np.unique(touch[shirt[touch]])]).query(v[shirt])[0]
    out[shirt] = np.clip(near / COLLAR_M, 0, 1) ** 2
    return out


def _rim_ways(faces: np.ndarray, normals: np.ndarray, edge: np.ndarray, beyond: np.ndarray,
              hems: list[tuple], n: int) -> np.ndarray:
    """(C, 3) the way each cut point's two rings move, its garment's `edge` and what lies `beyond`:
    the mean of their normals on the hem's plane, eased along the hem by its neighbours' on the
    rim, so the garment's edge stays outside what continues and the rim never folds."""
    across = np.zeros((len(normals), 3))
    for on, _, normal, _ in hems:
        across[on & (np.arange(len(normals)) >= n)] = normal
    across = across[edge]
    rim = faces[((faces >= n) & np.isin((faces - n) % 4, (1, 2))).all(1)]
    link = (rim[:, :2] - n) // 4
    ring = sparse.csr_matrix((np.ones(2 * len(link)), (link.ravel(), link[:, ::-1].ravel())),
                             shape=(len(edge), len(edge)))
    ring.data[:] = 1.0

    def flat(way: np.ndarray) -> np.ndarray:
        way = way - (way * across).sum(1, keepdims=True) * across
        return way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)

    way = flat(normals[edge] + normals[beyond])
    for _ in range(4):
        way = flat(way + ring @ way)
    return way


def _hems(avatar: Avatar, part: np.ndarray, heads: dict[str, np.ndarray]) -> list[tuple]:
    """Each hem the mesh is cut along: the vertices it may cut (its bone's, or the trunk's for the
    shirt's at the waist), each vertex's signed distance to its plane in metres, negative on the
    garment that ends there, the plane's unit normal, pointing away from that garment, and the
    garment's index into REGIONS. The gloves' cuffs end GLOVE_CUFF_M up the forearm from the
    wrist."""
    v = avatar.vertices.cpu().numpy().astype(float)
    out = []
    for s in "lr":
        for bone, child, end, garment in (("uparm", "lowarm", SLEEVE_END, "shirt"),
                                          ("upleg", "lowleg", SHORTS_END, "shorts")):
            a, b = heads[f"{s}_{bone}"], heads[f"{s}_{child}"]
            length = np.linalg.norm(b - a)
            out.append((part == f"{s}_{bone}", (v - a) @ (b - a) / length - end * length,
                        (b - a) / length, REGIONS.index(garment)))
        elbow, wrist = heads[f"{s}_lowarm"], heads[f"{s}_wrist"]
        up = (elbow - wrist) / np.linalg.norm(elbow - wrist)
        out.append((part == f"{s}_lowarm", (v - wrist) @ up - GLOVE_CUFF_M, up,
                    REGIONS.index("gloves")))
    out.append((np.isin(part, TORSO), heads["root"][2] + WAIST_M - v[:, 2],
                np.array([0.0, 0.0, -1.0]), REGIONS.index("shirt")))
    return out


def _worn(label: np.ndarray, garment: int) -> np.ndarray:
    """Whether each label is `garment`, the gloves' three regions counting as one garment."""
    if REGIONS[garment] in GLOVES:
        return np.isin(label, [REGIONS.index(r) for r in GLOVES])
    return label == garment


def _cut(avatar: Avatar, label: np.ndarray, hems: list[tuple]) -> Avatar:
    """`avatar` with its mesh cut along `hems`: each triangle with all its corners on one hem's
    bone (or trunk) and corners on both sides of its garment's edge is split on the plane, and a
    rim of two triangles per split joins the garment's edge to the far side. Each edge the plane
    crosses adds four vertices at its point on the plane, in this order: the garment's edge, the
    rim's on the garment's side, the rim's on the far side and the far side's; `dress` moves them
    apart. Both sides keep the texture where the plane crosses it, so `regions` reads each texel
    where it lies on the body; the rim, which covers no texel, samples NUDGE_UV inside the garment,
    square to the cut."""
    faces, face_uv = avatar.faces.cpu().numpy(), avatar.face_uv.cpu().numpy()
    uv = avatar.uv.cpu().numpy().astype(float)
    first, coords, pairs, shares, extra = {}, {}, [], [], []
    keep, new_faces, new_uv = np.ones(len(faces), bool), [], []

    def point(i: int, o: int, t: float) -> int:
        if (i, o) not in first:
            first[(i, o)] = len(avatar.vertices) + 4 * len(pairs)
            pairs.append((i, o))
            shares.append(t)
        return first[(i, o)]

    def coord(at: np.ndarray, key: tuple | None = None) -> int:
        if key in coords:
            return coords[key]
        extra.append(at)
        if key is not None:
            coords[key] = len(uv) + len(extra) - 1
        return len(uv) + len(extra) - 1

    for on, g, _, garment in hems:
        inside = _worn(label, garment)[faces]
        for f in np.flatnonzero(keep & on[faces].all(1) & inside.any(1) & ~inside.all(1)):
            keep[f] = False
            s = inside[f]
            lone = int(np.flatnonzero(s != (s.sum() >= 2))[0])
            (L, P, Q), (uL, uP, uQ) = (np.roll(x, -lone) for x in (faces[f], face_uv[f]))
            cuts = []
            for o, uo in ((P, uP), (Q, uQ)):
                i, ui, out, uout = (L, uL, o, uo) if s[lone] else (o, uo, L, uL)
                t = g[i] / (g[i] - g[out]) if g[i] != g[out] else 0.0
                at = uv[ui] + t * (uv[uout] - uv[ui])
                cuts.append((point(i, out, t), coord(at, (i, out, ui, uout)), at))
            (p, p_uv, p_at), (q, q_uv, q_at) = cuts
            across = np.array([p_at[1] - q_at[1], q_at[0] - p_at[0]])
            across *= np.sign(across @ (uv[uL if s[lone] else uP] - p_at)) / max(
                np.linalg.norm(across), 1e-12)
            p_rim, q_rim = (coord(x + NUDGE_UV * across) for x in (p_at, q_at))
            if s[lone]:
                tri = [((L, p, q), (uL, p_uv, q_uv)), ((p + 3, P, Q), (p_uv, uP, uQ)),
                       ((p + 3, Q, q + 3), (p_uv, uQ, q_uv))]
                (a, a_rim), (b, b_rim) = (q, q_rim), (p, p_rim)
            else:
                tri = [((L, p + 3, q + 3), (uL, p_uv, q_uv)), ((p, P, Q), (p_uv, uP, uQ)),
                       ((p, Q, q), (p_uv, uQ, q_uv))]
                (a, a_rim), (b, b_rim) = (p, p_rim), (q, q_rim)
            # the rim runs the garment's edge the other way round from the garment's triangles
            tri += [((a + 1, b + 1, b + 2), (a_rim, b_rim, b_rim)),
                    ((a + 1, b + 2, a + 2), (a_rim, b_rim, a_rim))]
            new_faces += [corners for corners, _ in tri]
            new_uv += [corners for _, corners in tri]
    return avatar.split(np.repeat(np.array(pairs), 4, 0), np.repeat(np.array(shares), 4),
                        np.r_[faces[keep], np.array(new_faces)], np.r_[uv, np.array(extra)],
                        np.r_[face_uv[keep], np.array(new_uv)])


def _along_hems(step: np.ndarray, hems: list[tuple]) -> np.ndarray:
    """`step` (V, 3) with its part across each hem's plane taken out near the hem: all of it on
    the plane, none from RAMP_M on, and in between a share that falls with the distance, so a
    vertex on a hem's plane stays on it."""
    out = step.copy()
    for on, g, normal, _ in hems:
        hold = on * np.clip(1 - np.abs(g) / RAMP_M, 0, 1)
        out -= (hold * (out @ normal))[:, None] * normal
    return out


def _segments(avatar: Avatar) -> np.ndarray:
    """Each of the rig's joints' body segment (`trackviz.avatar.segment`), indexable by joint."""
    return np.array([segment(n) for n in avatar.names])


def _heads(avatar: Avatar) -> dict[str, np.ndarray]:
    """Where each joint of the rig sits at rest."""
    rest = avatar.rest[:, :3, 3].cpu().numpy()
    return {n: rest[i] for i, n in enumerate(avatar.names)}


def _label(point: np.ndarray, part: np.ndarray, heads: dict[str, np.ndarray],
           neck: np.ndarray | None = None, normal: np.ndarray | None = None,
           palms: dict[str, np.ndarray] | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each point's garment region, an index into REGIONS, from where it sits at rest and the body
    segment that moves it most; how far towards its garment's hem it lies, 0 at the top and 1 at
    the hem; and whether it is on a trim: within COLLAR_M of the bare neck `neck` (points at rest),
    or within CUFF_M, HEM_M or SOCK_BAND_M of a sleeve's, the shorts' or a sock's edge. A hand,
    fingers included, is the gloves, and with the points' unit `normal` and each hand's palm
    direction (`_palms`) the palm where it faces the palm by more than PALM_COS; the forearm up to
    GLOVE_CUFF_M from the wrist joint is the gloves' cuff, its strap between STRAP_M."""
    label, flare = np.zeros(len(point), np.uint8), np.zeros(len(point))
    trim = np.zeros(len(point), bool)
    base = heads["c_neck"]
    below_collar = point[:, 2] < base[2] + NECK_SLOPE * (point[:, 1] - base[1])
    waist = heads["root"][2] + WAIST_M
    chest = heads["c_spine3"][2]
    # the trunk wears the shirt up to where the neck takes over, which is the crew neck's own edge;
    # the collar's plane only cuts the neck, lower in front
    torso = np.isin(part, TORSO) | (np.isin(part, ("c_neck", "c_head")) & below_collar)
    shirt = torso & (point[:, 2] >= waist)
    label[shirt] = REGIONS.index("shirt")
    flare[shirt] = np.clip((chest - point[shirt, 2]) / (chest - waist), 0, 1)
    label[torso & (point[:, 2] < waist)] = REGIONS.index("shorts")
    if neck is not None and len(neck):
        worn = np.flatnonzero(shirt)
        trim[worn[cKDTree(neck).query(point[worn])[0] < COLLAR_M]] = True
    for s in "lr":
        for bone, child, end, region, band in (("uparm", "lowarm", SLEEVE_END, "shirt", CUFF_M),
                                               ("upleg", "lowleg", SHORTS_END, "shorts", HEM_M),
                                               ("lowleg", "foot", None, "socks", SOCK_BAND_M)):
            on = np.flatnonzero(part == f"{s}_{bone}")
            a, b = heads[f"{s}_{bone}"], heads[f"{s}_{child}"]
            along = (point[on] - a) @ (b - a) / ((b - a) @ (b - a))
            covered = along > SOCKS_START if end is None else along < end
            label[on[covered]] = REGIONS.index(region)
            share = band / np.linalg.norm(b - a)
            if end is not None:
                flare[on[covered]] = np.clip(along[covered] / end, 0, 1)
                trim[on[covered & (along > end - share)]] = True
            else:
                trim[on[covered & (along < SOCKS_START + share)]] = True
        label[np.isin(part, (f"{s}_foot", f"{s}_ball"))] = REGIONS.index("socks")
        hand = part == f"{s}_wrist"
        label[hand] = REGIONS.index("gloves")
        if normal is not None:
            label[hand & (normal @ palms[s] > PALM_COS)] = REGIONS.index("palm")
        on = np.flatnonzero(part == f"{s}_lowarm")
        elbow, wrist = heads[f"{s}_lowarm"], heads[f"{s}_wrist"]
        up = (point[on] - wrist) @ ((elbow - wrist) / np.linalg.norm(elbow - wrist))
        label[on[up < GLOVE_CUFF_M]] = REGIONS.index("gloves")
        label[on[(up >= STRAP_M[0]) & (up < STRAP_M[1])]] = REGIONS.index("strap")
    return label, flare, trim


def _palms(avatar: Avatar) -> dict[str, np.ndarray]:
    """Each hand's palm direction at rest, by side: the thinnest axis of the hand's vertices,
    turned the way the fingertips move when the fingers close into the avatar's curl."""
    still = Motion(np.tile([0.0, 0.0, 0.0, 1.0], (1, len(BONES), 1)), np.zeros((1, 3)),
                   np.zeros((1, len(PROPORTIONS))), np.ones(1, bool))
    with torch.no_grad():
        curled = avatar.forward(still)[0, :, :3, 3].cpu().numpy()
    rest = avatar.rest[:, :3, 3].cpu().numpy()
    v = avatar.vertices.cpu().numpy().astype(float)
    part = _segments(avatar)[avatar.index[:, 0].cpu().numpy()]
    out = {}
    for s in "lr":
        hand = v[part == f"{s}_wrist"] - v[part == f"{s}_wrist"].mean(0)
        thin = np.linalg.eigh(hand.T @ hand)[1][:, 0]
        tips = [avatar.names.index(f"{s}_{f}3") for f in ("index", "middle", "ring", "pinky")]
        out[s] = thin * np.sign(thin @ (curled[tips] - rest[tips]).mean(0))
    return out


def _neighbour_mean(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    """(n, n) the operator that averages each vertex's neighbours along the mesh's edges."""
    i = np.r_[faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    j = np.r_[faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    adjacent = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    adjacent.data[:] = 1.0                      # an edge shared by two triangles counts once
    return sparse.diags(1.0 / np.maximum(np.asarray(adjacent.sum(1)).ravel(), 1)) @ adjacent


def _taubin(v: np.ndarray, mean: sparse.csr_matrix, moving: np.ndarray, hems: list[tuple],
            ease: np.ndarray) -> np.ndarray:
    """`v` with the `moving` vertices smoothed by TAUBIN's λ and μ passes (`mean` averages the
    neighbours), each step scaled by `ease` (V,) and near a hem only along its plane
    (`_along_hems`); the others stay put and hold the cloth's edges."""
    lam, mu, passes = TAUBIN
    out = v.copy()
    for _ in range(passes):
        for k in (lam, mu):
            out[moving] += (ease[:, None] * _along_hems(k * (mean @ out - out), hems))[moving]
    return out


def numbers(avatar: Avatar) -> dict[str, list[float]]:
    """Where the shirt number goes, in the rig's frame at rest: for the back and the chest, the
    box's centre (x, z) and height in metres. The viewer projects the digits along y, the back's
    read from behind and the chest's from the front, on the surface facing that way."""
    neck = _heads(avatar)["c_neck"]
    return {name: [float(neck[0]), float(neck[2] - top - height / 2), height]
            for name, (top, height) in (("back", NUMBER_BACK), ("chest", NUMBER_CHEST))}


def _barycentric(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(n, 3) barycentric coordinates of points `p` (n, 2) in triangles `tri` (n, 3, 2), clipped
    to the triangle so a texel centre just outside its edge reads the edge."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 ** 2) < 1e-12, 1e-12, d00 * d11 - d01 ** 2)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - v - w, v, w], 1), 0, 1)
    return bary / bary.sum(1, keepdims=True)
