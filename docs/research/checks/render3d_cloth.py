"""Whether the kit as it is built can drape: the clip's shirts and shorts simulated on their own
mesh, and the seat of the shorts laid over its hull at rest, against the cloth as it is drawn,
which follows the skinning.

The kit is the skin's own surface stood off the body (`trackviz.kit.dress`), so the cloth has no
cut of its own and no body under it. Simulated, each of its points hangs from its place on the
skin by a leash, none at the collar, the chest and the waistband and LEASH_M at the hems, and is
tethered to the nearest pinned point along the cloth, at the length the cloth has at rest;
gravity, the body's own motion and the air it runs into do the rest, an edge resisting its
stretch and not its shortening, and no point passing under the skin it covers. Laid, the back of
the shorts' seat is moved onto the convex hull of the shorts at rest and nothing is simulated.

Read on the clip's bodies as the viewer builds them: how far the cloth moves, how much its edges
stretch against how much they do as skinned, how much of it lies inside the bare body, how deep
the seat's midline lies under the hull of the shorts round the pelvis on the lowest bodies, and
what the page's channel, a basis and int8 codes over the rest mesh, would lose of it. Needs the
`avatars` extra, the pose data and a GPU.

    python docs/research/checks/render3d_cloth.py [--figure PNG]
"""
import contextlib
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prototypes" / "viewer3d"))

from extract_pose import CLIP  # noqa: E402
from trackviz import avatar, kit, pose, strides  # noqa: E402
from trackviz.avatar import BONES, CHUNK, Motion, _lbs, vertex_normals  # noqa: E402
from trackviz.io import skillcorner as sc  # noqa: E402
from trackviz.viewer.data import (at_pose, avatars, bodies, facing, kicks_of, lend,  # noqa: E402
                                  touches, tracking)

SUBSTEPS, ITERATIONS, RELAX, SETTLE = 8, 8, 1.3, 25
LEASH_M, LEASH_POWER = {"body": 0.06, "sleeve": 0.03, "leg": 0.05}, 1.5
WAISTBAND_M, SEAT_RAMP_M, BACKSTOP_M = 0.03, 0.08, 0.003
STRETCH, SLACK, BEND = 1.0, 0.1, 0.3
AIR_PER_S, WIND_PER_M, GRAVITY = 4.0, 4.8, 9.81
REACH_M, PASSES = 0.05, 10                     # the seat laid over its hull, and eased
LOW, FREE_M = 5, 1e-3                          # the lowest bodies, a percentile of the roots


def fitted() -> tuple[avatar.Avatar, avatar.Avatar, Motion, int]:
    """The clip's bodies as `trackviz.viewer.data` builds them: the bare avatar, the dressed one
    with its correctives' basis, every body's motion and how many players a frame holds."""
    w = CLIP
    match = sc.read_match(w.match_id)
    _, pl, order, xy, ball = tracking(match, w)
    index, tracked = {p: i for i, p in enumerate(order)}, at_pose(xy, w)
    joints = pose.load_joints(w.match_id)
    rows = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                  & joints.pose_frame_id.between(w.p0, w.p0 + w.p - 1)]
    k, n, body, err, lent = lend(strides.Library.load(), *bodies(rows, index, tracked, w),
                                 tracked, ball, w, order)
    velocity = np.nan_to_num(at_pose(np.stack([
        pl.pivot(index="frame_id", columns="player_id", values=c)[order].to_numpy()
        for c in ("vx", "vy")], -1), w))
    ev = sc.read_events(w.match_id)
    pp = ev[(ev.frame_end >= w.f0) & (ev.frame_start <= w.f1)
            & (ev.event_type == "player_possession")].sort_values(["frame_start", "event_id"])
    bare = avatar.Avatar.build()
    dressed, motion, _, _, _ = avatars(kit.dress(bare), k, n, body, err, tracked,
                                       facing(xy, ball, w), velocity, None,
                                       kicks_of(touches(pp, index, w), w), lent)
    return bare, dressed, motion, len(order)


def garment(bare: avatar.Avatar, dressed: avatar.Avatar) -> dict:
    """The cloth on the dressed mesh: the vertices simulated, each one's leash, its triangles,
    its edges (those of the triangles, then one across each pair of them, which resists a fold)
    and the edges that end on each vertex; the shorts round the pelvis and their seat's midline."""
    n = len(bare.vertices)
    part = kit._segments(bare)[bare.index[:, 0].cpu().numpy()]
    heads = kit._heads(bare)
    label, flare, _ = kit._label(bare.vertices.cpu().numpy().astype(float), part, heads)
    pair = dressed.added[0].cpu().numpy()
    role = np.arange(len(pair)) % 4
    side = np.where(role < 2, pair[:, 0], pair[:, 1])
    label, part = np.r_[label, label[side]], np.r_[part, part[side]]
    flare = np.r_[flare, np.where(role < 2, 1.0, flare[side])]
    role = np.r_[np.full(n, -1), role]
    shirt, shorts = kit.REGIONS.index("shirt"), kit.REGIONS.index("shorts")
    sim = np.flatnonzero(np.isin(label, (shirt, shorts)) & ~np.isin(role, (1, 2)))
    local = np.full(len(label), -1)
    local[sim] = np.arange(len(sim))
    rest = dressed.vertices.cpu().numpy().astype(float)
    faces = dressed.faces.cpu().numpy()
    on_shorts = label[sim] == shorts
    leash = np.where(np.char.endswith(part[sim], "uparm"), LEASH_M["sleeve"],
                     LEASH_M["body"]) * flare[sim] ** LEASH_POWER
    # the shorts hang from their waistband: free from WAISTBAND_M under the waist, the seat too
    under = heads["root"][2] + kit.WAIST_M - WAISTBAND_M - rest[sim, 2]
    leash[on_shorts] = LEASH_M["leg"] * np.clip(under[on_shorts] / SEAT_RAMP_M, 0, 1)
    pelvis = on_shorts & np.isin(part[sim], kit.TORSO)
    back = vertex_normals(rest, faces)[sim, 1]

    tri = faces[(local[faces] >= 0).all(1)]
    tri = local[tri[(label[tri] == label[tri[:, :1]]).all(1)]]
    half = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    opposite = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]])
    order = np.lexsort((half[:, 1], half[:, 0]))
    half, opposite = half[order], opposite[order]
    same = (half[1:] == half[:-1]).all(1)
    stretch = half[np.r_[True, ~same]]
    edges = np.r_[stretch, np.stack([opposite[:-1][same], opposite[1:][same]], 1)]
    ends = [[] for _ in sim]
    for e, (i, j) in enumerate(edges):
        ends[i].append((e, 1.0))
        ends[j].append((e, -1.0))
    at = np.full((len(sim), max(map(len, ends))), len(edges))
    sign = np.zeros(at.shape, np.float32)
    for v, es in enumerate(ends):
        at[v, :len(es)], sign[v, :len(es)] = zip(*es)
    return {"sim": sim, "leash": leash, "faces": tri, "edges": edges, "n_stretch": len(stretch),
            "at": at, "sign": sign, "shirt": ~on_shorts, "pelvis": pelvis,
            "count": np.maximum(((sign != 0) & (at < len(stretch))).sum(1), 1),
            "seat": pelvis & (np.abs(rest[sim, 0]) < 0.04) & (back > 0.3),
            "back": sim[pelvis & (back > 0.2)]}


def posed(dressed: avatar.Avatar, motion: Motion, sim: torch.Tensor, skin: torch.Tensor,
          normal: torch.Tensor, x: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
    """(B, S, 3) each: the cloth as drawn, the skin under it and the skin's normal; or, with the
    cloth `x` (B, S, 3), what each of its points is moved by on the rest mesh, on top of the
    body's correctives, for the skinning to take it there."""
    out, dense = ([], [], []), dressed._dense[sim]
    for i in range(0, len(motion), CHUNK):
        m = motion[i:i + CHUNK]
        coef = torch.as_tensor(m.correctives, dtype=torch.float32, device=dressed.device)
        corr = torch.einsum("bk,kvn->bvn", coef, dressed.basis[:, sim])
        blend = torch.einsum("vj,bjmn->bvmn", dense,
                             (dressed.forward(m) @ dressed._unbind)[:, :, :3])
        if x is not None:
            back = torch.linalg.solve(blend[..., :3], (x[i:i + CHUNK] - blend[..., 3])[..., None])
            out[0].append(back[..., 0] - dressed.vertices[sim] - corr)
            continue
        for store, rest in zip(out, (dressed.vertices[sim], skin[sim])):
            store.append(torch.einsum("bvmn,bvn->bvm", blend[..., :3], rest + corr)
                         + blend[..., 3])
        turned = torch.einsum("bvmn,vn->bvm", blend[..., :3], normal)
        out[2].append(turned / turned.norm(dim=-1, keepdim=True).clamp(min=1e-9))
    return tuple(torch.cat(o) for o in out if o)


def tethers(rest: np.ndarray, g: dict) -> tuple[np.ndarray, np.ndarray]:
    """(N, S) each: the pinned vertex nearest each cloth vertex along each player's cloth, and
    how far along it, the length the cloth does not stretch past."""
    e, s = g["edges"][:g["n_stretch"]], len(g["sim"])
    to, far = [], []
    for lengths in rest[:, :g["n_stretch"]]:
        d, _, source = dijkstra(csr_matrix((lengths, (e[:, 0], e[:, 1])), shape=(s, s)),
                                directed=False, indices=np.flatnonzero(g["leash"] <= FREE_M),
                                min_only=True, return_predecessors=True)
        to.append(np.where(source >= 0, source, np.arange(s)))
        far.append(np.where(np.isfinite(d), d, 0.0))
    return np.array(to), np.array(far)


def simulate(a: torch.Tensor, s: torch.Tensor, n: torch.Tensor, rest: torch.Tensor, g: dict
             ) -> torch.Tensor:
    """(P, N, S, 3) the cloth, pose frame by pose frame, from where it is drawn `a`, the skin
    under it `s` and its normal `n`, each (P, N, S, 3), and its edges' lengths at rest (N, E):
    position-based dynamics, every correction a gather and a sum over a fixed axis, so a body's
    cloth is the same whatever stands beside it."""
    dev = a.device
    e = torch.as_tensor(g["edges"], device=dev)
    leash = torch.as_tensor(g["leash"], dtype=torch.float32, device=dev)
    free = (leash > FREE_M).float()
    weight = (free[e[:, 0]] + free[e[:, 1]]).clamp(min=1e-9)
    stiff = torch.full((len(e),), BEND, device=dev)
    stiff[:g["n_stretch"]] = STRETCH
    at = torch.as_tensor(g["at"], device=dev)
    sign = torch.as_tensor(g["sign"], device=dev)[None, :, :, None]
    share = (RELAX * free / torch.as_tensor(g["count"], dtype=torch.float32, device=dev))[:, None]
    down = torch.tensor([0.0, 0.0, -GRAVITY], device=dev)
    h, zero = 1 / pose.POSE_FPS / SUBSTEPS, torch.zeros(a.shape[1], 1, 3, device=dev)
    to, far = (torch.as_tensor(z, device=dev) for z in tethers(rest.cpu().numpy(), g))
    far, held = far.float(), torch.arange(a.shape[1], device=dev)[:, None]

    def step(x, v, a0, a1, s0, s1, n0, n1, va):
        for k in range(1, SUBSTEPS + 1):
            at_a, at_s = torch.lerp(a0, a1, k / SUBSTEPS), torch.lerp(s0, s1, k / SUBSTEPS)
            at_n = torch.lerp(n0, n1, k / SUBSTEPS)
            at_n = at_n / at_n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            floor = ((at_a - at_s) * at_n).sum(-1).clamp(max=BACKSTOP_M)
            # the air moves with the body in its wake, and presses the cloth it runs into
            v = va + (v + h * down - va) * float(np.exp(-AIR_PER_S * h))
            v = v - (h * WIND_PER_M * (va * at_n).sum(-1).clamp(min=0) ** 2)[..., None] * at_n
            p = x + h * v
            for _ in range(ITERATIONS):
                d = p[:, e[:, 1]] - p[:, e[:, 0]]
                length = d.norm(dim=-1).clamp(min=1e-9)
                c = length - rest
                push = (torch.where(c > 0, stiff, SLACK) * c / weight / length)[..., None] * d
                p = p + share * (torch.cat([push, zero], 1)[:, at] * sign).sum(2)
                pin = at_a[held, to]
                off = p - pin
                p = pin + off * (far / off.norm(dim=-1).clamp(min=1e-9)).clamp(max=1)[..., None]
                p = p + (floor - ((p - at_s) * at_n).sum(-1)).clamp(min=0)[..., None] * at_n
                off = p - at_a
                p = at_a + off * (leash / off.norm(dim=-1).clamp(min=1e-9)).clamp(max=1)[..., None]
            x, v = p, (p - x) / h
        return x, v

    x, v = a[0].clone(), torch.zeros_like(a[0])
    for _ in range(SETTLE):                     # at rest on the first frame before it moves
        x, v = step(x, v, a[0], a[0], s[0], s[0], n[0], n[0], torch.zeros_like(v))
    v, out = v + (a[1] - a[0]) * pose.POSE_FPS, [x]
    for f in range(1, len(a)):
        x, v = step(x, v, a[f - 1], a[f], s[f - 1], s[f], n[f - 1], n[f],
                    (a[f] - a[f - 1]) * pose.POSE_FPS)
        out.append(x)
    return torch.stack(out)


def laid(dressed: avatar.Avatar, g: dict) -> tuple[avatar.Avatar, np.ndarray]:
    """The dressed avatar with the back of the shorts' seat moved along its normals onto the
    convex hull of the shorts at rest, REACH_M at most, and eased; and how far each moved."""
    v, faces = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
    normals, back = vertex_normals(v, faces), g["back"]
    eq = ConvexHull(v[g["sim"][~g["shirt"]]]).equations
    along = normals[back] @ eq[:, :3].T
    gap = -(v[back] @ eq[:, :3].T + eq[:, 3])
    out = v.copy()
    out[back] += normals[back] * np.clip(np.where(along > 1e-6, gap / np.maximum(along, 1e-6),
                                                  np.inf).min(1), 0, REACH_M)[:, None]
    mean = kit._neighbour_mean(faces, len(v))
    for _ in range(PASSES):
        for k in kit.TAUBIN[:2]:
            out[back] += k * (mean @ out - out)[back]
    return (replace(dressed, vertices=torch.as_tensor(out, dtype=torch.float32,
                                                      device=dressed.device)),
            np.linalg.norm(out - v, axis=1)[back])


def cleft(cloth: np.ndarray, g: dict) -> np.ndarray:
    """(B,) how deep the seat's midline lies under the convex hull of the shorts round the
    pelvis, the deepest of its points, centimetres."""
    seat, out = g["seat"][g["pelvis"]], []
    for pts in cloth[:, g["pelvis"]].astype(float):
        eq = ConvexHull(pts).equations
        out.append((-(pts[seat] @ eq[:, :3].T + eq[:, 3])).min(1).max() * 100)
    return np.array(out)


def figure(png: str, cases: np.ndarray, dressed: avatar.Avatar, motion: Motion, g: dict,
           a: torch.Tensor, x: torch.Tensor, n_players: int) -> None:
    """A row per body: the cloth as drawn and simulated, from one side and from behind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = dressed.faces.cpu().numpy()
    cloth = np.zeros(len(dressed.vertices), bool)
    cloth[g["sim"]] = True
    light = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])
    fig = plt.figure(figsize=(28, 7 * len(cases)))
    for r, row in enumerate(cases):
        body = dressed.skin(motion[[row]])[0].cpu().numpy()
        frame, slot = divmod(int(row), n_players)
        mid = a[frame, slot].mean(0).cpu().numpy()
        way = (a[frame, slot][torch.as_tensor(g["seat"], device=a.device)].mean(0)
               - a[frame, slot].mean(0)).cpu().numpy()
        turn = np.degrees(np.arctan2(way[1], way[0]))
        for c, (name, at, azim) in enumerate((("as drawn", a, 60), ("simulated", x, 60),
                                              ("as drawn", a, 0), ("simulated", x, 0))):
            ax = fig.add_subplot(len(cases), 4, 4 * r + c + 1, projection="3d")
            v = body.copy()
            v[g["sim"]] = at[frame, slot].cpu().numpy()
            near = (np.abs(v - mid) < 0.5).all(1)
            for tris, colour in ((faces[~cloth[faces].any(1) & near[faces].all(1)],
                                  np.array([0.75, 0.75, 0.75])),
                                 (g["sim"][g["faces"]], np.array([0.2, 0.45, 0.85]))):
                t = v[tris]
                normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                ax.add_collection3d(Poly3DCollection(
                    t, facecolors=(0.3 + 0.7 * np.abs(normal @ light))[:, None] * colour,
                    edgecolors="none"))
            for setter, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
                setter(m - 0.42, m + 0.42)
            ax.set_box_aspect((1, 1, 1), zoom=1.5)
            ax.view_init(elev=8, azim=turn + azim)
            ax.set_axis_off()
            ax.set_title(f"slot {slot}, pose frame {frame}: {name}", fontsize=11)
    fig.savefig(png, dpi=80, bbox_inches="tight")
    print(f"{png} written", file=sys.stderr)


def read(bare: avatar.Avatar, dressed: avatar.Avatar, motion: Motion, n_players: int) -> None:
    """Every line of the check, over the bodies of `fitted`."""
    g, dev = garment(bare, dressed), dressed.device
    sim, frames = torch.as_tensor(g["sim"], device=dev), len(motion) // n_players
    pair, share = dressed.added
    skin = torch.cat([bare.vertices, torch.lerp(bare.vertices[pair[:, 0]],
                                                bare.vertices[pair[:, 1]], share[:, None])])
    faces = dressed.faces.cpu().numpy()
    normal = torch.as_tensor(vertex_normals(skin.cpu().numpy().astype(float), faces),
                             dtype=torch.float32, device=dev)
    free = torch.as_tensor(g["leash"] > FREE_M, device=dev)
    print(f"{len(sim)} of the mesh's {len(dressed.vertices)} vertices are cloth, "
          f"{g['shirt'].sum()} the shirt's; {int(free.sum())} hang free, on a leash of a median "
          f"{np.median(g['leash'][g['leash'] > FREE_M]) * 100:.1f} cm; {g['n_stretch']} edges")

    a, s, n = (z.reshape(frames, n_players, len(sim), 3)
               for z in posed(dressed, motion, sim, skin, normal[sim]))
    still = Motion(np.tile([0.0, 0.0, 0.0, 1.0], (n_players, len(BONES), 1)),
                   np.zeros((n_players, 3)), motion.proportions[:n_players],
                   np.ones(n_players, bool))
    e = torch.as_tensor(g["edges"], device=dev)
    at_rest = dressed.skin(still)[:, sim]
    rest = (at_rest[:, e[:, 1]] - at_rest[:, e[:, 0]]).norm(dim=-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    x = simulate(a, s, n, rest, g)
    torch.cuda.synchronize()
    took = time.perf_counter() - t0
    print(f"simulated: {frames} pose frames of {n_players} bodies in {took:.1f} s, "
          f"{took / frames * 1000:.0f} ms a frame", file=sys.stderr)
    print(f"simulated: {frames} pose frames of {n_players} bodies, any point not a number: "
          f"{bool(torch.isnan(x).any())}")
    moved = (x - a).norm(dim=-1)[..., free].flatten().cpu().numpy() * 100
    end = ((x - a).norm(dim=-1) > 0.98 * torch.as_tensor(g["leash"], device=dev))[..., free]
    print(f"the free points lie a median {np.median(moved):.2f} cm from where they are drawn, "
          f"p95 {np.percentile(moved, 95):.2f}; {end.float().mean().item():.1%} of them at the "
          f"end of their leash")

    keep = (g["leash"][g["edges"][:g["n_stretch"]]] > FREE_M).all(1) & (
        rest[0, :g["n_stretch"]].cpu().numpy() > 0.005)
    ek, at_ease = e[:g["n_stretch"]][torch.as_tensor(keep, device=dev)], rest[
        :, :g["n_stretch"]][:, torch.as_tensor(keep, device=dev)]
    for name, cloth in (("as drawn", a), ("simulated", x)):
        strain = ((cloth[..., ek[:, 1], :] - cloth[..., ek[:, 0], :]).norm(dim=-1) / at_ease - 1
                  ).flatten().cpu().numpy() * 100
        print(f"edges between two free points, {name}: stretched a median {np.median(strain):+.1f}%"
              f", p95 {np.percentile(strain, 95):+.1f}, p99 {np.percentile(strain, 99):+.1f}; "
              f"{(strain > 10).mean():.1%} of them over 10%")

    rows = np.linspace(0, len(motion) - 1, 60).astype(int)
    body = _lbs(dressed.forward(motion[rows]) @ dressed._unbind, skin[None] + torch.einsum(
        "bk,kvn->bvn", torch.as_tensor(motion.correctives[rows], dtype=torch.float32, device=dev),
        dressed.basis), dressed._dense).cpu().numpy()
    for name, cloth in (("as drawn", a), ("simulated", x)):
        deep = []
        for b, pts in zip(body, cloth.reshape(-1, len(sim), 3)[rows].cpu().numpy()):
            near = cKDTree(b).query(pts)[1]
            deep.append(((pts - b[near]) * vertex_normals(b.astype(float), faces)[near]).sum(1))
        deep = np.concatenate(deep) * 100
        print(f"the cloth inside the bare body, {name}, over {len(rows)} bodies: "
              f"{(deep < -0.2).mean():.2%} of its points deeper than 2 mm, the deepest "
              f"{-deep.min():.1f} cm")

    root = torch.cat([dressed.forward(motion[i:i + CHUNK])[:, dressed.names.index("root"), 2, 3]
                      for i in range(0, len(motion), CHUNK)]).cpu().numpy()
    low = np.flatnonzero(motion.measured & (root < np.percentile(root[motion.measured], LOW)))
    spread = np.flatnonzero(motion.measured)[::40]
    flat, moved = laid(dressed, g)
    print(f"laid over its hull at rest: {len(moved)} points of the seat moved a median "
          f"{np.median(moved) * 100:.2f} cm, {moved.max() * 100:.2f} at most")
    for name, pick in ((f"the {len(low)} measured bodies with the lowest {LOW}% of roots, under "
                        f"{root[low].max():.2f} m", low),
                       (f"{len(spread)} measured bodies evenly spread", spread)):
        drawn, simulated = (cleft(z.reshape(-1, len(sim), 3)[pick].cpu().numpy(), g)
                            for z in (a, x))
        over = cleft(torch.cat([flat.skin(motion[pick[i:i + CHUNK]])[:, sim]
                                for i in range(0, len(pick), CHUNK)]).cpu().numpy(), g)
        print(f"the seat under the shorts' hull, {name}: a median {np.median(drawn):.2f} cm as "
              f"drawn, {np.median(simulated):.2f} simulated (shallower on "
              f"{(simulated < drawn).mean():.0%}) and {np.median(over):.2f} laid over its hull "
              f"(on {(over < drawn).mean():.0%})")

    delta = posed(dressed, motion, sim, skin, normal[sim], x.reshape(-1, len(sim), 3))[0]
    size = delta.norm(dim=-1)[:, free].flatten().cpu().numpy() * 1000
    measured = np.flatnonzero(motion.measured)
    sample = measured[np.linspace(0, len(measured) - 1, min(8192, len(measured))).astype(int)]
    for k in (32, 64):
        basis = avatar.principal(delta[sample], k)
        codes, scale = avatar.encode(delta, basis)
        back = torch.einsum("bk,kvn->bvn", torch.as_tensor(codes * scale, device=dev),
                            torch.as_tensor(basis.astype(np.float32), device=dev))
        miss = (back - delta).norm(dim=-1)[:, free].flatten().cpu().numpy() * 1000
        print(f"through a basis of {k} components and int8 codes the simulated cloth lies a "
              f"median {np.median(miss):.2f} mm off itself, p95 {np.percentile(miss, 95):.2f}, "
              f"of offsets of a median {np.median(size):.1f} mm on the rest mesh")
    if "--figure" in sys.argv:
        figure(sys.argv[sys.argv.index("--figure") + 1], low[np.argsort(root[low])][::57],
               dressed, motion, g, a, x, n_players)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):           # the build's own lines, with its times
        clip = fitted()
    with torch.no_grad():
        read(*clip)
