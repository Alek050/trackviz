"""How `trackviz.avatar.IDENTITY` was fitted: MHR's 20 body identity components, from Anny's
footballer.

The record of that fit, not a check that runs on the package: it reads Anny's footballer from
`trackviz.avatar` as it stood at commit 1099543, before MHR replaced Anny, and needs anny 0.6.1,
mhr 1.0.1 and MHR's v1.0.1 assets where `trackviz.avatar.assets()` keeps them. Both bodies stand at
rest in the pitch frame (metres, z up, facing -y), MHR's measures scaled to Anny's stature. A
measure is a tape: the perimeter of the convex hull of the mesh's section by a plane, over the
triangles of one part. The body components are fitted by Levenberg-Marquardt on finite differences,
with a unit Gaussian prior on each coefficient and the head's and hands' components at MHR's mean,
to (a) the five girths (chest, waist, hip, thigh, upper arm), or (b) the girth profiles: the torso
at nine heights from crotch to armpit (girth, breadth, depth) and each upper arm, forearm, thigh
and calf at seven points along the bone, both sides. `avatar.IDENTITY` is (b), printed as c_b.
"""
from pathlib import Path

import numpy as np
import torch
from mhr.mhr import MHR
from scipy.spatial import ConvexHull, QhullError

from trackviz import avatar

DEV = torch.device("cuda")
R = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])     # MHR's y up to the pitch's z up
MHR_ASSETS = Path("~/.cache/trackviz/mhr-1.0.1").expanduser()
TORSO_T, LIMB_T = np.linspace(0.1, 0.9, 9), np.linspace(0.2, 0.8, 7)
PROFILE_T = np.arange(0.03, 0.96, 0.01)
SEGMENTS = {"upper arm": ("upperarm", "lowerarm", "uparm", "lowarm"),
            "forearm": ("lowerarm", "hand", "lowarm", "wrist"),
            "thigh": ("thigh", "calf", "upleg", "lowleg"),
            "calf": ("calf", "foot", "lowleg", "talocrural")}
SIGMA_GIRTH, SIGMA_SPAN, STEP, ROUNDS = 0.01, 0.005, 0.25, 12
HEAD = ("head", "jaw", "teeth", "tongue", "eye", "neck")
HAND = ("wrist", "pinky", "ring", "middle", "index", "thumb")


def part(name: str) -> str:
    """torso, arm_l, arm_r, leg_l or leg_r for a bone of Anny's (upperarm_l) or a joint of MHR's
    (l_uparm)."""
    side = name[-1] if name[-2:] in ("_l", "_r") else name[0] if name[:2] in ("l_", "r_") else ""
    if any(k in name for k in ("upperarm", "lowerarm", "hand", "uparm", "lowarm") + HAND):
        return f"arm_{side}"
    if any(k in name for k in ("thigh", "calf", "foot", "ball", "upleg", "lowleg", "talocrural",
                               "subtalar", "transversetarsal")):
        return f"leg_{side}"
    return "torso"


class Body:
    """A mesh's parts and joints, ready to be measured with its vertices given apart."""

    def __init__(self, faces, top, joint, anny):
        self.parts = np.array([part(t) for t in top])
        self.faces, self.joint, self.anny = faces, joint, anny
        self.edges = {}
        for keep in ("torso", "arm_l", "arm_r", "leg_l", "leg_r", "not_arm"):
            inside = (self.parts != "arm_l") & (self.parts != "arm_r") if keep == "not_arm" \
                else self.parts == keep
            f = faces[inside[faces].all(1)]
            e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)
            self.edges[keep] = np.unique(e, axis=0)
        upper = np.array(["upperarm" in t or "uparm" in t for t in top])
        trunk = np.array([any(k in t for k in ("spine", "clavicle")) for t in top])
        e = self.edges_all = np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]],
                                                      faces[:, [2, 0]]], 1), axis=0)
        self.armpit_vertices = np.unique(e[(upper[e[:, 0]] & trunk[e[:, 1]])
                                           | (upper[e[:, 1]] & trunk[e[:, 0]])])

    def point(self, bone: str, side: str) -> np.ndarray:
        return self.joint[f"{bone}_{side}" if self.anny else f"{side}_{bone}"]

    def measures(self, v: np.ndarray) -> dict[str, np.ndarray]:
        """Stature, the five girths and the profiles, in metres."""
        knee = np.mean([self.point("calf" if self.anny else "lowleg", s)[2] for s in "lr"])
        crotch = v[(np.abs(v[:, 0]) < 0.01) & (v[:, 2] > knee), 2].min()
        armpit = v[self.armpit_vertices, 2].min()

        def horizontal(t: float) -> np.ndarray:
            return section(v, self.edges["not_arm"], np.r_[0, 0, crotch + t * (armpit - crotch)],
                           np.r_[0.0, 0, 1])

        profile = np.array([tape(horizontal(t))[0] for t in PROFILE_T])
        torso = np.array([tape(horizontal(t)) for t in TORSO_T]).ravel()
        limbs, upper_arm = [], []
        for name, (a0, a1, m0, m1) in SEGMENTS.items():
            b0, b1 = (a0, a1) if self.anny else (m0, m1)
            group = "arm" if name in ("upper arm", "forearm") else "leg"
            for s in "lr":
                p, q = self.point(b0, s), self.point(b1, s)
                limbs += [tape(section(v, self.edges[f"{group}_{s}"], p + t * (q - p), q - p))[0]
                          for t in LIMB_T]
                if name == "upper arm":
                    upper_arm.append(tape(section(v, self.edges[f"arm_{s}"], (p + q) / 2,
                                                  q - p))[0])
        below = section(v, self.edges["not_arm"], np.r_[0, 0, crotch - 0.01], np.r_[0.0, 0, 1])
        thigh = np.mean([tape(below[below[:, 0] * sign > 0])[0] for sign in (1, -1)])
        bands = [(PROFILE_T >= lo) & (PROFILE_T <= hi)
                 for lo, hi in ((0.7, 0.95), (0.35, 0.75), (0.03, 0.35))]
        where = [PROFILE_T[b][np.argmax(profile[b] * s)] for b, s in zip(bands, (1, -1, 1))]
        five = np.array([profile[bands[0]].max(), profile[bands[1]].min(),
                         profile[bands[2]].max(), thigh, np.mean(upper_arm)])
        return {"stature": v[:, 2].max() - v[:, 2].min(), "five": five, "where": where,
                "profiles": np.r_[torso, limbs], "crotch": crotch - v[:, 2].min(),
                "armpit": armpit - v[:, 2].min()}


def section(v: np.ndarray, edges: np.ndarray, at: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Where the edges cross the plane through `at` with `normal`: (P, 3)."""
    n = normal / np.linalg.norm(normal)
    d = (v - at) @ n
    a, b = edges[:, 0], edges[:, 1]
    cross = d[a] * d[b] < 0
    a, b = a[cross], b[cross]
    t = (d[a] / (d[a] - d[b]))[:, None]
    return v[a] + t * (v[b] - v[a])


def tape(points: np.ndarray) -> tuple[float, float, float]:
    """A tape around a section (P, 3): its convex hull's perimeter, and its breadth (x) and depth
    (y) when it is horizontal."""
    if len(points) < 3:
        return np.nan, np.nan, np.nan
    centre = points.mean(0)
    w = np.linalg.svd(points - centre, full_matrices=False)[2]
    try:
        girth = ConvexHull((points - centre) @ w[:2].T).area
    except QhullError:
        return np.nan, np.nan, np.nan
    return girth, np.ptp(points[:, 0]), np.ptp(points[:, 1])


def mhr_rest(model, c: np.ndarray, body: int) -> np.ndarray:
    ident = torch.zeros(1, 45, device=DEV)
    ident[0, :body] = torch.as_tensor(c, dtype=torch.float32, device=DEV)
    with torch.no_grad():
        v, _ = model(ident, torch.zeros(1, 204, device=DEV), None, apply_correctives=False)
    return (v[0].cpu().numpy().astype(float) @ R) / 100


def levenberg_marquardt(residual, n: int) -> np.ndarray:
    """argmin |residual(c)|^2 + |c|^2 over c in R^n, on finite differences of STEP, a step taken
    only if it lowers the cost."""
    c, damp = np.zeros(n), 1.0
    r = residual(c)
    cost = r @ r + c @ c
    for k in range(ROUNDS):
        jac = np.stack([(residual(c + STEP * e) - r) / STEP for e in np.eye(n)], 1)
        trial = c - np.linalg.solve(jac.T @ jac + (1 + damp) * np.eye(n), jac.T @ r + c)
        rt = residual(trial)
        if rt @ rt + trial @ trial < cost:
            c, r, cost, damp = trial, rt, rt @ rt + trial @ trial, damp / 3
        else:
            damp *= 4
        print(f"  round {k}: misfit {r @ r:.2f}, prior {c @ c:.2f}, damping {damp:.3g}", flush=True)
    return c


av = avatar.Avatar.build()
anny_v = av.vertices.cpu().numpy().astype(float)
anny = Body(av.faces.cpu().numpy(), np.array(avatar.BONES)[av.index[:, 0].cpu().numpy()],
            {b: av.rest[i, :3, 3].cpu().numpy().astype(float) for i, b in enumerate(avatar.BONES)},
            anny=True)

model = MHR.from_files(folder=MHR_ASSETS, device=DEV, lod=1)
ch = model.character
names = list(ch.skeleton.joint_names)
top = np.array(names)[np.asarray(ch.skin_weights.index)[:, 0]]
with torch.no_grad():
    _, skel = model(torch.zeros(1, 45, device=DEV), torch.zeros(1, 204, device=DEV), None)
mhr = Body(np.asarray(ch.mesh.faces), top,
           {n: (skel[0, i, :3].cpu().numpy().astype(float) @ R) / 100 for i, n in enumerate(names)},
           anny=False)

shapes = np.asarray(ch.blend_shape.shape_vectors)[:45]
d2 = (shapes ** 2).sum(-1)
head = np.array([any(k in t for k in HEAD) for t in top])
hand = np.array([any(k in t for k in HAND) for t in top])
share = np.c_[d2[:, head].sum(1), d2[:, hand].sum(1)] / d2.sum(1, keepdims=True)
for lo, hi in ((0, 20), (20, 40), (40, 45)):
    print(f"identity components {lo}-{hi - 1}: share of their movement on the head "
          f"{share[lo:hi, 0].min():.2f}-{share[lo:hi, 0].max():.2f}, on the hands "
          f"{share[lo:hi, 1].min():.2f}-{share[lo:hi, 1].max():.2f}")
body = int(np.argmax(share[:, 0] > 0.5))              # the first component that is mostly head
assert body > 0, "no identity component moves mostly the head"
print(f"body components: 0-{body - 1}")

target = anny.measures(anny_v)
mean = mhr.measures(mhr_rest(model, np.zeros(body), body))
for name, m in (("Anny", target), ("MHR mean", mean)):
    print(f"{name}: stature {m['stature']:.3f} m, crotch {m['crotch']:.3f} and armpit "
          f"{m['armpit']:.3f} above the soles; chest, waist and hip taken at "
          f"{', '.join(f'{t:.2f}' for t in m['where'])} of crotch to armpit")


def scaled(c: np.ndarray) -> dict[str, np.ndarray]:
    m = mhr.measures(mhr_rest(model, c, body))
    s = target["stature"] / m["stature"]
    return {k: m[k] * s for k in ("five", "profiles")} | {"stature": m["stature"]}


spans = np.tile([SIGMA_GIRTH, SIGMA_SPAN, SIGMA_SPAN], len(TORSO_T))
sigma_b = np.r_[spans, np.full(len(target["profiles"]) - len(spans), SIGMA_GIRTH)]
print("(a) the five girths")
c_a = levenberg_marquardt(
    lambda c: np.nan_to_num((scaled(c)["five"] - target["five"]) / SIGMA_GIRTH), body)
print("(b) the profiles")
c_b = levenberg_marquardt(
    lambda c: np.nan_to_num((scaled(c)["profiles"] - target["profiles"]) / sigma_b), body)

rows = {"Anny's footballer": target, "MHR mean": scaled(np.zeros(body)), "MHR (a)": scaled(c_a),
        "MHR (b)": scaled(c_b)}
print(f"\nstature: Anny {target['stature']:.3f} m, MHR {rows['MHR mean']['stature']:.3f} m; MHR's "
      "measures below scaled to Anny's stature, cm")
print(f"{'':18}{'chest':>8}{'waist':>8}{'hip':>8}{'thigh':>8}{'arm':>8}  profiles: RMS off Anny")
for name, m in rows.items():
    off = np.sqrt(np.nanmean(((m["profiles"] - target["profiles"]) / sigma_b) ** 2))
    print(f"{name:18}" + "".join(f"{100 * x:8.1f}" for x in m["five"]) + f"  {off:.2f} sigma")
print("c_a", np.round(c_a, 2).tolist())
print("c_b", np.round(c_b, 6).tolist())
