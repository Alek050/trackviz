"""TRACAB skeletons on trackviz's own 3D viewer page: its dressed avatars, pitch, light and cameras.

    .env/bin/python docs/prototypes/tracab3d/viewer.py MATCH.parquet --live
    .env/bin/python docs/prototypes/tracab3d/viewer.py MATCH.parquet
    .env/bin/python docs/prototypes/tracab3d/viewer.py MATCH.parquet --start F --seconds 60

The whole match is written as a page with its windows in a folder beside it, which the page
fetches as playback nears them and drops behind it, so a browser holds a few minutes at a time.
With --live the page is served on this computer (127.0.0.1) and opened at once: each window is
posed when the page first asks for it (a few times faster than it plays), and between asks the
ones after it, then the rest. Without it, every window is posed first and the folder is served
like any (`python -m http.server`: a browser fetches nothing from a page opened as a file). With
--seconds it is one page with its windows inside, opened as it is.

No fit: TRACAB's 21 points already give the pose. Each body part's turn is read off its points
(the frame of its bone and its bend, against the same frame on MHR at rest), the spine and neck
spread between pelvis, chest and head, and each player's proportions fitted once to their median
bone lengths. MHR's pose correctives, the flesh's give at the joints, come from MHR's own network
(a sparse layer and a ReLU on each joint's turn, then 3000 blend shapes), which folds onto the
viewer's 64 corrective components as one 3000 x 64 matrix, built once from MHR's release and
cached. Everything is numpy: no torch, no pymomentum.

A whole match is laid out first, from who is on the pitch frame by frame (a few columns of the
file, not the points): its windows, a line-up each, who is who and the keepers, in layout.json.
Each window posed is kept (w_###.bin), and each player's proportions and feet, fitted in the
first window they play in, in fits.json: a window waits for those first windows, so it comes out
the same whichever order the windows are posed in. Run again, a window already posed is read
back, so a stopped run goes on where it stopped. All of it holds while the skeleton file, its
metadata, the frame rate, the keepers the kits file names and WINDOWS_VERSION are the same; the
kits' colours are the page's, so a new kits file only writes the page again.

The avatar the viewer dresses (mesh, rig, kit regions, gloves, corrective basis) is the same for
every match: it is read once from a page trackviz published (`--template`, else the repository's
gh-pages branch, else GitHub) and cached.

The officials take three slots of their own after the 22, the referee and the assistants, who
carry a flag; an official the data does not have on a frame is not drawn. A player sent off keeps
his slot while TRACAB tracks him off the pitch, and is then not drawn; a team down to ten plays on
in windows of their own. What the page leaves out, for now: events, offside lines and layers, and
shirt patterns (the viewer paints one shirt colour).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from scipy.spatial.transform import Rotation

import trackviz.viewer
from trackviz import rotations, style
from trackviz.io import tracab
from trackviz.viewer import PALETTE, pack, ports

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import KITS, check_kits, merged, mhr_archive, pitch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PAGE = Path(trackviz.viewer.__file__).with_name("page.html")
# the published goal page on the gh-pages branch of the GitHub repository this clone came from
TEMPLATE_PAGE = "gh-pages/viewer/goal.html"
KEEP = ("avatar", "xthreat_top", "vision", "mark", "drawing", "ports", "events")
WINDOW_S = 60                     # a window's length; the page keeps a few around the one shown
# The windows' make: raise it with any change to how a window is posed or packed (the retarget,
# the ground, the correctives, the arrays), so every match's cache is built again once.
WINDOWS_VERSION = 2
TEAM_SIZE = 11
# the share of a player's frames whose lowest contact is lower than at a planted foot: a
# stride's lowest moments, without the odd slip or fall
GROUND_PERCENTILE = 10
OFFICIALS = {0: ("REF", "Referee"), 1: ("AR", "Assistant 1"), 2: ("AR", "Assistant 2")}
PERIOD_CLOCK = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60, 5: 120 * 60}
MHR_V = 18439                     # MHR's LOD 1 vertices: the first rows of the viewer's basis
TO_PITCH = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
LEFT, FORWARD = np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])   # MHR at rest, on the pitch
# each driven joint's turn: its segment's, or a blend of two segments' (the spine, the neck)
SPREAD = {"root": ("pelvis", "pelvis", 0.0), "c_spine0": ("pelvis", "chest", 0.25),
          "c_spine1": ("pelvis", "chest", 0.5), "c_spine2": ("pelvis", "chest", 0.75),
          "c_spine3": ("chest", "chest", 0.0), "c_neck": ("chest", "head", 0.5),
          "c_head": ("head", "head", 0.0)}
for _s in "lr":
    for _b in ("upleg", "lowleg", "foot", "uparm", "lowarm"):
        SPREAD[f"{_s}_{_b}"] = (f"{_s}_{_b}",) * 2 + (0.0,)
# the parts of a body Law 11 counts, for each body's hindmost and foremost x
OFFSIDE_PARTS = [i for i, n in enumerate(tracab.PART_NAMES)
                 if "elbow" not in n and "wrist" not in n]


def cache_dir() -> Path:
    return Path(os.environ.get("TRACKVIZ_CACHE", Path.home() / ".cache" / "trackviz"))


# ── what every TRACAB page shares with trackviz's ─────────────────────────────────────────────

def template(source: Path | None = None) -> dict:
    """The avatar and the page's constants from a page trackviz published, cached."""
    cached = cache_dir() / "viewer-template.json.gz"
    if source is None and cached.is_file():
        return json.loads(gzip.decompress(cached.read_bytes()))
    if source is not None:
        html = source.read_text(encoding="utf-8")
    else:
        git = subprocess.run(["git", "-C", str(REPO), "show", "origin/gh-pages:viewer/goal.html"],
                             capture_output=True, text=True)
        if git.returncode == 0:
            html = git.stdout
        else:
            origin = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                                    capture_output=True, text=True).stdout.strip()
            slug = origin.removesuffix(".git").replace(":", "/").split("github.com/")[-1]
            if "github.com" not in origin or slug.count("/") != 1:
                raise SystemExit("no published trackviz page to take the avatar from: give one "
                                 "with --template")
            url = f"https://raw.githubusercontent.com/{slug}/{TEMPLATE_PAGE}"
            print(f"reading trackviz's avatar from {url}", file=sys.stderr)
            with urllib.request.urlopen(url) as r:
                html = r.read().decode("utf-8")
    start = html.index(pack.DATA_TAG) + len(pack.DATA_TAG)
    data = json.loads(html[start:html.index("</script>", start)])
    keep = {k: data[k] for k in KEEP}
    keep["events"] = {**keep["events"], "rows": [], "missing": []}
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(gzip.compress(json.dumps(keep).encode(), 6, mtime=0))
    return keep


def write_page(path: Path, data: dict) -> None:
    """trackviz.viewer.page.write_page, without the modelling imports it sits among."""
    page = PAGE.read_text(encoding="utf-8")
    muted = [f"--muted-{r.replace('_', '-')}: {c};" for r, c in style.muted(PALETTE).roles.items()]
    tokens = "\n".join([style.css(PALETTE), *muted]).replace("\n", "\n    ")
    scripts = "\n".join(f.read_text() for f in ports.files())
    credit = ("`The bodies follow SkillCorner's 3D body pose. A player the camera does not see "
              "is grey. Their position is real and their posture is estimated. ` +\n  "
              "`Shirt colours come from the match sheet, and the goalkeepers' are chosen to "
              "stand out.<br><br>` +\n  `Created using SkillCorner Open Data.<br>")
    assert page.count(credit) == 1, "page.html's credit changed: update viewer.py's copy"
    page = page.replace(credit, "`The bodies follow TRACAB's 3D skeletons, posed from its 21 "
                        "points.<br><br>` +\n  `")
    page = page.replace("/* __PALETTE__ */", tokens).replace("/* __PORTS__ */", scripts)
    path.write_text(page.replace("__DATA__", json.dumps(data, separators=(",", ":"))),
                    encoding="utf-8")


# ── the rig, as the page composes it ─────────────────────────────────────────────────────────

def quat_matrix(q: list) -> np.ndarray:
    return Rotation.from_quat(q).as_matrix()


class Rig:
    """The viewer's rig (`Avatar.skeleton`) and its forward kinematics, as page.html's posePlayer:
    the root turned on the pitch from its rest and moved by its shift, every other joint down
    from its parent, its rest turn times its own, its offset the rest one plus what the player's
    proportions add."""

    def __init__(self, avatar: dict) -> None:
        rig = avatar["rig"]
        self.names = list(rig["names"])
        self.parent = np.array(rig["parent"])
        j = len(self.names)
        assert all(p < k for k, p in enumerate(self.parent)), "parents come before children"
        rest = np.frombuffer(base64.b64decode(avatar["rest"]), np.float32).reshape(j, 4, 4)
        rest = rest.astype(np.float64)
        self.rest_r, self.rest_p = rest[:, :3, :3], rest[:, :3, 3]
        self.ql, self.tl = np.tile(np.eye(3), (j, 1, 1)), np.zeros((j, 3))
        for k in range(1, j):
            m = np.linalg.inv(rest[self.parent[k]]) @ rest[k]
            self.ql[k], self.tl[k] = m[:3, :3], m[:3, 3]
        self.lengths = np.array(rig["lengths"])                       # (9, J, 3)
        self.root = self.names.index("root")
        self.root_p = np.array(rig["root"]["position"])
        self.root_q = quat_matrix(rig["root"]["rotation"])
        self.slots = list(rig["slots"])                                # 29 joints, the root first
        self.n_slots = len(self.slots) + rig["twist_slots"]
        self.curl = {j: quat_matrix(q) for j, q in zip(rig["fingers"], rig["curl"])}
        self.at = {n: k for k, n in enumerate(self.names)}
        # how far each proportion moves each joint at rest, for fitting a player's proportions
        self.reach = np.zeros((len(self.lengths), j, 3))
        for k in range(1, j):
            if k != self.root:
                p = self.parent[k]
                self.reach[:, k] = self.reach[:, p] + self.lengths[:, k] @ self.rest_r[p].T

    def joint(self, name: str) -> np.ndarray:
        return self.rest_p[self.at[name]]

    def turns(self, want: dict[str, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
        """(n, J, 3, 3) each joint's own turn and (n, J, 3, 3) its world turn, for the driven
        joints' world turns `want`; every other joint at rest, the fingers curled."""
        j = len(self.names)
        ql = np.tile(np.eye(3), (n, j, 1, 1))
        for k, m in self.curl.items():
            ql[:, k] = m
        rw = np.empty((n, j, 3, 3))
        rw[:, 0] = self.rest_r[0]
        ql[:, self.root] = want["root"] @ self.root_q.T
        rw[:, self.root] = want["root"]
        for k in range(1, j):
            if k == self.root:
                continue
            p = self.parent[k]
            name = self.names[k]
            if name in want:
                ql[:, k] = self.ql[k].T @ np.swapaxes(rw[:, p], -1, -2) @ want[name]
            rw[:, k] = rw[:, p] @ self.ql[k] @ ql[:, k]
        return ql, rw

    def places(self, rw: np.ndarray, offsets: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """(n, J, 3) every joint's place, from the world turns, each body's offsets (n, J, 3)
        and the root's shift (n, 3)."""
        pw = np.empty(rw.shape[:2] + (3,))
        pw[:, 0] = self.rest_p[0]
        pw[:, self.root] = self.root_p + shift
        for k in range(1, len(self.names)):
            if k != self.root:
                p = self.parent[k]
                pw[:, k] = np.einsum("nab,nb->na", rw[:, p], offsets[:, k]) + pw[:, p]
        return pw

    def offsets(self, proportions: np.ndarray) -> np.ndarray:
        """(n, J, 3) each joint's offset from its parent for proportions (n, 9)."""
        return self.tl + np.einsum("np,pjc->njc", proportions, self.lengths)


# ── posing: TRACAB's points to the rig's turns ──────────────────────────────────────────────

def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame(primary: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The frame with x along `primary`, y towards `second` in their plane."""
    x = unit(primary)
    z = unit(np.cross(x, second))
    return np.stack([x, np.cross(z, x), z], -1)


def limb_normal(upper: np.ndarray, lower: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """A limb's bend normal, leaning on `fallback` as the limb straightens."""
    n = np.cross(upper, lower)
    s = np.clip(np.linalg.norm(n, axis=-1, keepdims=True)
                / (np.linalg.norm(upper, axis=-1, keepdims=True)
                   * np.linalg.norm(lower, axis=-1, keepdims=True) + 1e-9) / 0.3, 0, 1)
    return unit(unit(n) * s + unit(fallback) * (1 - s))


def limb_frame(bone: np.ndarray, normal: np.ndarray) -> np.ndarray:
    x = unit(bone)
    z = unit(normal - x * (normal * x).sum(-1, keepdims=True))
    return np.stack([x, np.cross(z, x), z], -1)


def segments(p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each segment's frame from points named as TRACAB names them."""
    up = p["neck"] - p["pelvis"]
    pelvis_lat = p["left_hip"] - p["right_hip"]
    chest_lat = p["left_shoulder"] - p["right_shoulder"]
    ears = (p["left_ear"] + p["right_ear"]) / 2
    out = {"pelvis": frame(pelvis_lat, up), "chest": frame(chest_lat, up),
           "head": frame(p["left_ear"] - p["right_ear"], p["nose"] - ears)}
    for s, side in (("l", "left"), ("r", "right")):
        ua = p[f"{side}_elbow"] - p[f"{side}_shoulder"]
        la = p[f"{side}_wrist"] - p[f"{side}_elbow"]
        na = limb_normal(ua, la, -chest_lat)
        out[f"{s}_uparm"], out[f"{s}_lowarm"] = limb_frame(ua, na), limb_frame(la, na)
        ul = p[f"{side}_knee"] - p[f"{side}_hip"]
        ll = p[f"{side}_ankle"] - p[f"{side}_knee"]
        nl = limb_normal(ul, ll, pelvis_lat)
        out[f"{s}_upleg"], out[f"{s}_lowleg"] = limb_frame(ul, nl), limb_frame(ll, nl)
        out[f"{s}_foot"] = frame(p[f"{side}_toe"] - p[f"{side}_heel"],
                                 p[f"{side}_ankle"] - p[f"{side}_heel"])
    return out


def rest_points(rig: Rig) -> dict[str, np.ndarray]:
    """TRACAB's points on MHR at rest: its joints, the ears beside the eyes, the nose ahead of
    them, and the heel and toe, which MHR has no joint for, 4 cm behind the subtalar joint and
    6 cm past the ball, 1 cm off the ground."""
    j = rig.joint
    head = j("c_head")
    eyes = (j("l_eye") + j("r_eye")) / 2
    out = {"pelvis": j("root"), "neck": j("c_neck"), "nose": eyes + 0.08 * FORWARD,
           "left_ear": np.array([head[0] + 0.08, *eyes[1:]]),
           "right_ear": np.array([head[0] - 0.08, *eyes[1:]])}
    out["left_ear"][1] = out["right_ear"][1] = head[1]
    for s, side in (("l", "left"), ("r", "right")):
        for part, joint in (("shoulder", "uparm"), ("elbow", "lowarm"), ("wrist", "wrist"),
                            ("hip", "upleg"), ("knee", "lowleg"), ("ankle", "foot")):
            out[f"{side}_{part}"] = j(f"{s}_{joint}")
        out[f"{side}_heel"] = j(f"{s}_subtalar") - 0.04 * FORWARD
        out[f"{side}_toe"] = j(f"{s}_ball") + 0.06 * FORWARD
        out[f"{side}_heel"][2] = out[f"{side}_toe"][2] = 0.01
    return out


def rest_segments(rig: Rig) -> dict[str, np.ndarray]:
    """The segments' frames at rest, built as the data's are, but for the head (its ears are
    guessed at rest), whose frame is MHR's own left and forward."""
    p = rest_points(rig)
    out = segments(p)
    out["head"] = frame(LEFT, FORWARD)
    for s in "lr":   # MHR's arms hang straight at rest: their bend leans on the body's right
        ua = rig.joint(f"{s}_lowarm") - rig.joint(f"{s}_uparm")
        la = rig.joint(f"{s}_wrist") - rig.joint(f"{s}_lowarm")
        na = limb_normal(ua, la, -LEFT)
        out[f"{s}_uparm"], out[f"{s}_lowarm"] = limb_frame(ua, na), limb_frame(la, na)
        ul = rig.joint(f"{s}_lowleg") - rig.joint(f"{s}_upleg")
        ll = rig.joint(f"{s}_foot") - rig.joint(f"{s}_lowleg")
        nl = limb_normal(ul, ll, LEFT)
        out[f"{s}_upleg"], out[f"{s}_lowleg"] = limb_frame(ul, nl), limb_frame(ll, nl)
    return out


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    ra = Rotation.from_matrix(a)
    return (ra * Rotation.from_rotvec(t * (ra.inv() * Rotation.from_matrix(b)).as_rotvec())
            ).as_matrix()


def driven(rig: Rig, rest_frames: dict, points: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each driven joint's world turn: its segment's turn from rest times its own rest turn."""
    delta = {k: f @ rest_frames[k].T for k, f in segments(points).items()}
    out = {}
    for name, (a, b, t) in SPREAD.items():
        d = delta[a] if a == b else slerp(delta[a], delta[b], t)
        out[name] = d @ rig.rest_r[rig.at[name]]
    return out


MEASURES = (("left_hip", "left_knee"), ("right_hip", "right_knee"), ("left_knee", "left_ankle"),
            ("right_knee", "right_ankle"), ("left_shoulder", "left_elbow"),
            ("right_shoulder", "right_elbow"), ("left_elbow", "left_wrist"),
            ("right_elbow", "right_wrist"), ("left_shoulder", "right_shoulder"),
            ("left_hip", "right_hip"), ("pelvis", "neck"), ("left_heel", "left_toe"),
            ("right_heel", "right_toe"))
CARRIED = {"pelvis": "root", "neck": "c_neck"}
for _s, _side in (("l", "left"), ("r", "right")):
    CARRIED.update({f"{_side}_shoulder": f"{_s}_uparm", f"{_side}_elbow": f"{_s}_lowarm",
                    f"{_side}_wrist": f"{_s}_wrist", f"{_side}_hip": f"{_s}_upleg",
                    f"{_side}_knee": f"{_s}_lowleg", f"{_side}_ankle": f"{_s}_foot",
                    f"{_side}_heel": f"{_s}_subtalar", f"{_side}_toe": f"{_s}_ball"})


def proportions(rig: Rig, points: dict[str, np.ndarray]) -> np.ndarray:
    """(9,) the proportions whose bones best match the player's median bone lengths, fitted on
    their linear change at rest, held a little towards none and within -0.5 to 1."""
    rest = rest_points(rig)
    rows, gaps = [], []
    for a, b in MEASURES:
        d = rest[b] - rest[a]
        length = np.linalg.norm(d)
        seen = np.nanmedian(np.linalg.norm(points[b] - points[a], axis=-1))
        if not np.isfinite(seen):
            continue
        move = rig.reach[:, rig.at[CARRIED[b]]] - rig.reach[:, rig.at[CARRIED[a]]]
        rows.append(move @ (d / length))
        gaps.append(seen - length)
    a, g = np.array(rows), np.array(gaps)
    fit = np.linalg.solve(a.T @ a + 1e-4 * np.eye(a.shape[1]), a.T @ g)
    return np.clip(fit, -0.5, 1.0)


# ── MHR's pose correctives, on the viewer's corrective components ───────────────────────────

def corrective_net(avatar: dict) -> tuple[sparse.csr_matrix, np.ndarray]:
    """MHR's correctives network as two matrices: its sparse first layer (3000, 750), and its
    blend shapes (3000, V, 3) folded onto the viewer's components (3000, K), the least-squares
    coefficients on its basis of each blend shape in metres on the pitch. Built once from MHR's
    release, streamed a chunk of blend shapes at a time, and cached."""
    k = avatar["components"]
    cached = cache_dir() / f"tracab-correctives-{k}.npz"
    if cached.is_file():
        z = np.load(cached)
        return sparse.csr_matrix((z["w"], (z["rows"], z["cols"])), shape=tuple(z["shape"])), z["c"]
    t0 = time.perf_counter()
    raw = np.frombuffer(gzip.decompress(base64.b64decode(avatar["basis"])), np.float16)
    basis = raw.reshape(k, avatar["vertices"], 3)[:, :MHR_V].reshape(k, -1).astype(np.float64)
    project = basis.T @ np.linalg.inv(basis @ basis.T)                # (3V, K)
    with zipfile.ZipFile(mhr_archive()) as z:
        with zipfile.ZipFile(z.open("assets/corrective_activation.npz")) as act:
            idx = np.load(act.open("0.sparse_indices.npy"))
            w = np.load(act.open("0.sparse_weight.npy"))
            shape = np.load(act.open("posedirs_sparse_mask.npy")).shape
        with zipfile.ZipFile(z.open("assets/corrective_blendshapes_lod1.npz")) as bs, \
                bs.open("corrective_blendshapes.npy") as f:
            version = np.lib.format.read_magic(f)
            (n, v, _), _, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                   else np.lib.format.read_array_header_2_0(f))
            assert v == MHR_V and dtype == np.float32, (v, dtype)
            c = np.empty((n, k))
            for i in range(0, n, 100):
                m = min(100, n - i)
                chunk = np.frombuffer(f.read(m * v * 3 * 4), np.float32).reshape(m, v, 3)
                c[i:i + m] = (chunk.astype(np.float64) @ TO_PITCH / 100).reshape(m, -1) @ project
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cached, w=w, rows=idx[0], cols=idx[1], shape=np.array(shape), c=c.astype(np.float32))
    print(f"MHR's correctives on the viewer's components in {time.perf_counter() - t0:.0f} s, "
          f"cached in {cached}", file=sys.stderr)
    return sparse.csr_matrix((w, (idx[0], idx[1])), shape=shape), c.astype(np.float32)


def correctives(net: tuple, ql: np.ndarray) -> np.ndarray:
    """(n, K) each body's corrective coefficients from its joints' own turns (n, J, 3, 3): the
    6D features of every joint below the root, as mhr.utils.batch6DFromXYZ, through the net."""
    first, fold = net
    turn = ql[:, 2:]
    six = np.concatenate([turn[..., :, 0], turn[..., :, 1]], -1)
    six[..., 0] -= 1
    six[..., 4] -= 1
    hidden = np.maximum(first @ six.reshape(len(ql), -1).T, 0).T
    return hidden.astype(np.float32) @ fold


# ── a window ─────────────────────────────────────────────────────────────────────────────────

def neutral_offside(p: int) -> dict:
    """No offside line on any frame: TRACAB's skeletons say nothing of play."""
    return {"line": [None] * p, "by": [""] * p, "attack": [0] * p, "setter": [-1] * p,
            "point": [None] * p, "estimated": [False] * p, "attackers": [[] for _ in range(p)],
            "held": [""] * p, "played": [-1] * p, "plays": []}


def window(ctx: dict, s: tracab.Skeletons, slots: list[tuple[int | None, int]], number: int,
           period: int, f0: int, rows: slice, ends_run: bool) -> tuple[dict, bytes]:
    """Window `number`: frames `rows` of `s` for each slot's (column, id), packed as the viewer
    reads a window (trackviz.viewer.page.window_blob). A slot with no column, or a column with
    no point on a frame, is a body not drawn there, posed as the first slot's so it stays a body."""
    rig, fps = ctx["rig"], ctx["fps"]
    cols = [c if c is not None else slots[0][0] for c, _ in slots]
    pts = s.points[rows][:, cols]                                   # (F, slots, 21, 3)
    f, n = pts.shape[:2]
    present = np.isfinite(pts[:, :, tracab.PART_NAMES.index("pelvis"), 0])
    present[:, [k for k, (c, _) in enumerate(slots) if c is None]] = False
    stand_in = fill(s.points[rows][:, [slots[0][0]]])
    pts = np.where(present.any(0)[None, :, None, None], fill(pts), stand_in)
    named = {name: pts[:, :, i].reshape(f * n, 3) for i, name in enumerate(tracab.PART_NAMES)}
    want = driven(rig, ctx["rest"], named)
    ql, rw = rig.turns(want, f * n)
    ids = [pid for _, pid in slots]
    for k, pid in zip(range(n), ids):
        if pid not in ctx["proportions"] and present[:, k].any():
            ctx["proportions"][pid] = proportions(rig, {m: v[:, k] for m, v in
                                                        ((m, pts[:, :, i]) for i, m in
                                                         enumerate(tracab.PART_NAMES))})
    prop = np.array([ctx["proportions"].get(pid, np.zeros(len(rig.lengths))) for pid in ids])
    offsets = rig.offsets(np.tile(prop, (f, 1)))
    hips = [rig.at["l_upleg"], rig.at["r_upleg"]]
    at_zero = rig.places(rw, offsets, np.zeros((f * n, 3)))
    shift = ((named["left_hip"] + named["right_hip"]) / 2 - at_zero[:, hips].mean(1))
    # the feet on the turf: each player lifted (or lowered) once, so that over their first window
    # a planted foot's lowest contact, the heel's joint or the ball's, stands as high as at rest
    contact = [rig.at[j] for j in ("l_subtalar", "l_ball", "r_subtalar", "r_ball")]
    low = ((at_zero[:, contact, 2] - rig.rest_p[contact, 2]).min(1) + shift[:, 2]).reshape(f, n)
    for k, pid in enumerate(ids):
        if pid not in ctx["ground"] and present[:, k].any():
            ctx["ground"][pid] = -float(np.percentile(low[present[:, k], k], GROUND_PERCENTILE))
    shift[:, 2] += np.repeat([[ctx["ground"].get(pid, 0.0) for pid in ids]], f, 0).reshape(-1)
    q = np.zeros((f * n, rig.n_slots, 4))
    q[..., 3] = 1
    q[:, :len(rig.slots)] = Rotation.from_matrix(ql[:, rig.slots].reshape(-1, 3, 3)).as_quat() \
        .reshape(f * n, len(rig.slots), 4)
    coef = correctives(ctx["net"], ql).reshape(f, n, -1)
    scale = np.maximum(np.abs(coef).max((0, 1)) / 127, 1e-12)
    codes = np.clip(np.rint(coef / scale), -127, 127).astype(np.int8)
    pelvis = pts[:, :, tracab.PART_NAMES.index("pelvis")]
    step = np.diff(pelvis[..., :2], axis=0, prepend=pelvis[:1, :, :2])
    speed = np.linalg.norm(step, axis=-1) * fps
    speed = np.apply_along_axis(lambda v: np.convolve(v, np.ones(5) / 5, "same"), 0, speed)
    body_x = pts[:, :, OFFSIDE_PARTS, 0]
    ball = fill(s.ball[rows][:, None, None])[:, 0, 0]
    ball = np.where(np.isfinite(ball), ball, 0.0)
    meta = {"number": number, "period": period, "f0": f0, "frames": f, "pose_frames": f,
            "offset": 0.0, "clock0": ctx["clock0"](period, f0), "players": ids,
            "proportions": np.round(prop, 5).tolist(), "corrective_scale": scale.tolist(),
            "end": f0 + f if not ends_run else f0 + f - 1, "build": [f0, f0 + f - 1]}
    arrays = {"shift": np.rint(shift.reshape(f, n, 3) * 1e4).astype(np.int32),
              "correctives": codes, "measured": np.ones((f, n), np.uint8),
              "present": present.astype(np.uint8),
              "xy": np.rint(pelvis[..., :2] * 100).astype(np.int16),
              "speed": np.rint(speed * 100).astype(np.int16),
              "ball": np.rint(ball * 1000).astype(np.int32),
              "extent": np.rint(np.stack([body_x.min(-1), body_x.max(-1)], -1) * 100)
              .astype(np.int16)}
    extra = {"events": [], "goals": [], "layers": [], "inputs": [], "flights": [],
             "offside": neutral_offside(f),
             "check": {"touches": [], "contacts": [], "kicks": [], "flights": []}}
    rot = rotations.pack(q.reshape(f, n, rig.n_slots, 4))
    return meta, pack.encode(meta, arrays, rot, extra)


def fill(a: np.ndarray) -> np.ndarray:
    """`a` (F, ...) with each missing value the last seen, or the next before any is."""
    out = a.copy()
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    idx = np.where(bad, 0, np.arange(len(out)).reshape(-1, *[1] * (out.ndim - 1)))
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(out, idx, 0)
    back = ~np.isfinite(out)
    if back.any():
        first = np.argmax(np.isfinite(out), axis=0)
        out = np.where(back, np.take_along_axis(out, first[None], 0), out)
    return out


# ── the match ────────────────────────────────────────────────────────────────────────────────

def frame_range(path: Path) -> tuple[int, int]:
    col = pq.read_table(path, columns=["frame_number"])["frame_number"].to_numpy()
    return int(col.min()), int(col.max())


def signature(parquet: Path, meta_path: Path | None, fps: int, kits: dict, tpl: dict) -> str:
    """What a whole match's windows depend on: the skeleton file (its name, size and time), the
    metadata file, the frame rate, the keepers the kits file names, the avatar's rig, and
    WINDOWS_VERSION: not the code itself, so a change that leaves the windows as they were (the
    kits, the page, the designer) rebuilds nothing."""
    h = hashlib.sha256()
    st = parquet.stat()
    h.update(f"{parquet.name}|{st.st_size}|{st.st_mtime_ns}|{fps}|{WINDOW_S}".encode())
    h.update(Path(meta_path).read_bytes() if meta_path else b"")
    h.update(json.dumps(kits["keepers"], sort_keys=True).encode())
    h.update(tpl["avatar"]["rest"].encode())
    h.update(f"windows v{WINDOWS_VERSION}".encode())
    return h.hexdigest()


def save_json(path: Path, data: dict) -> None:
    """`data` into `path` through a file of its own, so a stopped run leaves the last whole one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


KIT_NAME = re.compile(r"^(.*?)\s*[-–—]\s*(home|away|third|thuis|uit)$", re.IGNORECASE)


def club(name: str) -> str:
    """A club's name as kits and metadata are matched on: lower case, no FC, SC and such."""
    words = re.sub(r"[^\w\s]", " ", name.lower()).split()
    return " ".join(w for w in words if w not in ("fc", "sc", "afc", "sv", "cf", "ac", "bv", "the"))


def club_kit(library: dict, team: str, worn: str) -> str | None:
    """The kit of the library a club wears at home or away: its club given (or read from a name
    like "Feyenoord - Home") as the metadata names it, give or take FC; away, its home kit when
    it has no away kit."""
    want, found = club(team), {}
    for name, k in library.items():
        if "keeper" not in k:
            continue
        m = KIT_NAME.match(name)
        their = k.get("team") or (m and m.group(1))
        use = k.get("worn") or (m and {"thuis": "home", "uit": "away"}.get(m.group(2).lower(),
                                                                         m.group(2).lower()))
        if their and want and (club(their) == want or club(their) in want.split()
                               or want in club(their).split()):
            found.setdefault(use or "home", name)
    return found.get(worn) or found.get("home")


def chosen_kits(raw: dict, home: str | None, away: str | None, officials: str | None,
                teams: tuple[str | None, str | None] = (None, None)) -> dict:
    """A kits file as build.py's KITS reads it. A library ({"kits": {name: kit}}, the kit designer
    writes one) gives each side the kit named on the command line, else its club's own (its home
    kit at home, its away kit away, `teams` the metadata's home and away names), else the one the
    file names for the side; a file without "kits" gives the sides' kits itself."""
    if "kits" not in raw:
        return raw
    library = {k: v for k, v in raw["kits"].items() if not k.startswith("_")}
    out = {k: v for k, v in raw.items() if k not in ("kits", "home", "away", "officials")}
    for side, name in (("home", home), ("away", away), ("officials", officials)):
        team = teams[0] if side == "home" else teams[1] if side == "away" else None
        name = name or (team and club_kit(library, team, side)) or raw.get(side)
        if name is None:
            continue
        if name not in library:
            raise SystemExit(f"no kit {name!r} for {side} in the kits file: it has "
                             + ", ".join(repr(k) for k in library))
        out[side] = {k: v for k, v in library[name].items() if k not in ("name", "team", "worn")}
        print(f"{side} wears {name!r}", file=sys.stderr)
    return out


def sleeve_colours(sleeves: str | dict | None) -> tuple[str | None, str | None]:
    """A shirt's sleeves, the wearer's left and right: one colour for both, each its own
    ({"left": .., "right": ..}), or None to follow the shirt's pattern."""
    if isinstance(sleeves, dict):
        return sleeves.get("left"), sleeves.get("right")
    return sleeves, sleeves


def kit(k: dict, keeper: bool) -> dict:
    """A kit as build.py resolves it, in the viewer's fields."""
    colours, pattern = k["shirt"]["colours"], k["shirt"].get("pattern", "solid")
    left, right = sleeve_colours(k["shirt"].get("sleeves"))
    out = {"shirt": colours[0], "shirt2": colours[-1], "pattern": pattern,
           "sleeve_left": left, "sleeve_right": right, "shorts": k["shorts"], "socks": k["socks"],
           "boots": k["boots"], "number": k["print"],
           "trim": k.get("trim") or left or k["print"],
           "source": "the kits file", "gloves": None, "palm": None, "strap": None}
    if keeper:
        gloves = k.get("gloves") or "#f4f4f4"
        out.update(gloves=gloves, palm=gloves, strap=k["shorts"])
    return out


def presence(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Who is on each frame, read without their points (a few columns of the file): the frames
    ascending, the people as (team, jersey) rows, and (frames, people) whether each is there."""
    t = pq.ParquetFile(path).read(columns=[
        "frame_number", "skeletons.list.element.team", "skeletons.list.element.jersey_number",
        "skeletons.list.element.parts_count"])
    frame = t["frame_number"].to_numpy().astype(np.int64)
    rank = np.empty(len(frame), np.int64)
    rank[np.argsort(frame, kind="stable")] = np.arange(len(frame))
    sk = t["skeletons"].combine_chunks()
    row = pc.list_parent_indices(sk).to_numpy()
    flat = pc.list_flatten(sk)
    team, jersey, count = (pc.struct_field(flat, f).to_numpy(zero_copy_only=False)
                           .astype(np.int64) for f in ("team", "jersey_number", "parts_count"))
    keep = np.isin(team, (1, 0, 3)) & (jersey >= 0) & (jersey < 1000) & (count > 0)
    keys, person = np.unique(team[keep] * 1000 + jersey[keep], return_inverse=True)
    here = np.zeros((len(frame), len(keys)), bool)
    here[rank[row[keep]], person] = True
    return np.sort(frame), np.stack([keys // 1000, keys % 1000], 1), here


def layout(path: Path, spans: list, size: int, info, kits: dict) -> dict:
    """The match's windows before any is posed, from who is on the pitch frame by frame: each
    window's frames, its slots ((team, jersey) or None for a body not drawn, and the id), and
    whether the next continues it; the players, with each side's keeper; the frames left out."""
    frame, people, listed = presence(path)
    team_of, jersey_of = people[:, 0], people[:, 1]
    column = {(int(t), int(j)): k for k, (t, j) in enumerate(people)}
    names = {(pl.team, pl.jersey): pl for pl in (info.players if info else ())}
    players, ids, keepers, last_lineup = {}, {}, {}, {}
    for jersey, (position, name) in OFFICIALS.items():
        players[3000 + jersey] = {"id": 3000 + jersey, "side": "officials", "number": "",
                                  "name": name, "position": position}
    windows, skipped = [], 0
    for period, a, b in spans:
        for c0 in range(a, b + 1, size):
            c1 = min(c0 + size - 1, b)
            sel = np.flatnonzero((frame >= c0) & (frame <= min(c1 + 1, b)))
            if not len(sel):
                continue
            fr, chunk = frame[sel], listed[sel]
            # the players' line-up splits windows; an official comes and goes within one
            here = chunk.copy()
            here[:, team_of == 3] = False
            change = np.flatnonzero((here[1:] != here[:-1]).any(1)) + 1
            bounds = [0, *change.tolist(), len(fr)]
            inside = int((fr <= c1).sum())
            for r0, r1 in zip(bounds[:-1], bounds[1:]):
                r1 = min(r1, inside)
                if r1 <= r0:
                    continue
                cols = np.flatnonzero(here[r0])
                home = sorted((k for k in cols if team_of[k] == 1), key=lambda k: jersey_of[k])
                away = sorted((k for k in cols if team_of[k] == 0), key=lambda k: jersey_of[k])
                if not (0 < len(home) <= TEAM_SIZE and 0 < len(away) <= TEAM_SIZE):
                    skipped += r1 - r0
                    continue
                for k in home + away:
                    key = (int(team_of[k]), int(jersey_of[k]))
                    if key[0] * 1000 + key[1] in ids:
                        continue
                    pl = names.get(key)
                    pid = (pl.player_id if pl and pl.player_id else (key[0] + 1) * 1000 + key[1])
                    if pid in players:          # an id the metadata gives twice: one of our own
                        pid = (key[0] + 1) * 1000000 + key[1]
                    ids[key[0] * 1000 + key[1]] = pid
                    name = (" ".join(x for x in ((pl.first_name[:1] + ".") if pl and pl.first_name
                                                 else "", pl.last_name if pl else "") if x)
                            if pl else "") or f"#{key[1]}"
                    players[pid] = {"id": pid, "side": tracab.TEAMS[key[0]], "number": key[1],
                                    "name": name, "position": ""}
                # a team short of 11: the slots of its players gone off, not drawn (a red card),
                # else of stand-ins no one sees
                slots = []
                for team, mine in ((1, home), (0, away)):
                    keys = [[int(team_of[k]), int(jersey_of[k])] for k in mine]
                    now = [ids[t * 1000 + j] for t, j in keys]
                    gone = [pid for pid in last_lineup.get(team, []) if pid not in now]
                    while len(now) + len(gone) < TEAM_SIZE:
                        ghost = -(team + 1) * 100 - len(gone)
                        players.setdefault(ghost, {"id": ghost, "side": tracab.TEAMS[team],
                                                   "number": "", "name": "", "position": ""})
                        gone.append(ghost)
                    slots += [[key, pid] for key, pid in zip(keys, now)]
                    slots += [[None, pid] for pid in gone[:TEAM_SIZE - len(now)]]
                    last_lineup[team] = now + gone[:TEAM_SIZE - len(now)]
                for jersey in OFFICIALS:
                    k = column.get((3, jersey))
                    on = k is not None and chunk[:, k].any()
                    slots.append([[3, jersey] if on else None, 3000 + jersey])
                # each side's keeper: the kits file's, else the deepest player of the first window
                for team, side, mine in ((1, "home", home), (0, "away", away)):
                    if team in keepers:
                        continue
                    if kits["keepers"].get(side) is not None:
                        keepers[team] = int(kits["keepers"][side])
                        continue
                    s = tracab.read_skeletons(path, int(fr[r0]), int(fr[r1 - 1]), teams=(team,))
                    at = {int(j): c for c, j in enumerate(s.jersey)}
                    depth = [np.nanmedian(np.abs(s.points[:, at[int(jersey_of[k])],
                                                          tracab.PART_NAMES.index("pelvis"), 0]))
                             for k in mine]
                    keepers[team] = int(jersey_of[mine[int(np.argmax(depth))]])
                ends = (r1 >= len(fr) or bool((here[r1] != here[r1 - 1]).any()) or c1 >= b)
                windows.append({"number": len(windows), "period": period, "f0": int(fr[r0]),
                                "last": int(fr[r1 - 1]), "frames": r1 - r0, "ends": bool(ends),
                                "slots": slots})
    for key, pid in ids.items():
        team, jersey = divmod(key, 1000)
        if team in (0, 1) and keepers.get(team) == jersey:
            players[pid]["position"] = "GK"
    return {"windows": windows, "players": list(players.values()), "skipped": skipped}


class Match:
    """A match's windows, each posed when first asked for and kept on disk: a window waits for
    the first window of each player in it who is not fitted yet (their proportions and how far
    their feet sit off the turf are fitted there), so every window comes out the same whatever
    order they are asked for in."""

    def __init__(self, path: Path, folder: Path | None, ctx: dict, lay: dict, sign: str):
        self.path, self.folder, self.ctx, self.lay, self.sign = path, folder, ctx, lay, sign
        self.lock = threading.RLock()
        self.first: dict[int, int] = {}
        for w in lay["windows"]:
            for key, pid in w["slots"]:
                if key is not None:
                    self.first.setdefault(pid, w["number"])
        self.fits = folder / "fits.json" if folder else None
        if self.fits and self.fits.is_file():
            got = json.loads(self.fits.read_text(encoding="utf-8"))
            ctx["proportions"] = {int(k): np.array(v) for k, v in got["proportions"].items()}
            ctx["ground"] = {int(k): v for k, v in got["ground"].items()}

    def file(self, k: int) -> Path:
        return self.folder / f"w_{k:03d}.bin"

    def built(self, k: int) -> bool:
        return self.folder is not None and self.file(k).is_file()

    def ensure(self, k: int) -> bytes | None:
        """Window k on disk (or, without a folder, its blob), posed now if it is not yet."""
        with self.lock:
            return None if self.built(k) else self.make(k)

    def make(self, k: int) -> bytes:
        with self.lock:
            w, ctx = self.lay["windows"][k], self.ctx
            for key, pid in w["slots"]:
                if key is not None and pid not in ctx["proportions"] and self.first[pid] < k:
                    self.make(self.first[pid])
            t0 = time.perf_counter()
            s = tracab.read_skeletons(self.path, w["f0"], w["last"], teams=(1, 0, 3))
            at = {(int(t), int(j)): c for c, (t, j) in enumerate(zip(s.team, s.jersey))}
            slots = [(at.get(tuple(key)) if key else None, pid) for key, pid in w["slots"]]
            meta, blob = window(ctx, s, slots, k, w["period"], w["f0"], slice(0, len(s.frame)),
                                w["ends"])
            if self.folder is not None:
                part = self.file(k).with_suffix(".part")
                part.write_bytes(blob)
                os.replace(part, self.file(k))
                save_json(self.fits, {
                    "signature": self.sign,
                    "proportions": {p: v.tolist() for p, v in ctx["proportions"].items()},
                    "ground": ctx["ground"]})
            print(f"window {k}: frames {meta['f0']}-{meta['f0'] + meta['frames'] - 1}, "
                  f"{len(blob) / 1e6:.1f} MB, {time.perf_counter() - t0:.0f} s", file=sys.stderr)
            return blob


def serve_live(match: Match, page: Path, port: int) -> None:
    """The page on 127.0.0.1, each window posed when the page first asks for it; between asks,
    the windows after the last one asked for, then the rest, so the match fills in as it plays."""
    n, folder = len(match.lay["windows"]), match.folder
    cond, wanted, failed, focus = threading.Condition(), set(), set(), [0]

    def work() -> None:
        while True:
            with cond:
                todo = sorted(k for k in wanted if not match.built(k) and k not in failed)
                rest = [k for k in [*range(focus[0], n), *range(focus[0])]
                        if not match.built(k) and k not in failed]
                k = (todo or rest or [None])[0]
                if k is None:
                    cond.wait(5)
                    continue
            try:
                match.ensure(k)
            except Exception as e:  # noqa: BLE001 (one window's failure is reported, not fatal)
                print(f"window {k} failed: {e!r}", file=sys.stderr)
                failed.add(k)
            with cond:
                wanted.discard(k)
                cond.notify_all()

    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass                    # the page stopped waiting (reloaded, closed, moved on)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            route = self.path.split("?")[0]
            if route in ("/", "/" + page.name):
                return self.send(200, page.read_bytes(), "text/html; charset=utf-8")
            m = re.fullmatch(rf"/{re.escape(folder.name)}/w_(\d+)\.bin", route)
            if not m or int(m.group(1)) >= n:
                return self.send(404, b"", "text/plain")
            k = int(m.group(1))
            with cond:
                focus[0] = k
                if not match.built(k):
                    wanted.add(k)
                    cond.notify_all()
                while not match.built(k) and k not in failed:
                    cond.wait(1)
            if k in failed:
                return self.send(500, b"this window failed: see the terminal", "text/plain")
            self.send(200, match.file(k).read_bytes(), "application/octet-stream")

        def log_message(self, *_: object) -> None:
            pass

    threading.Thread(target=work, daemon=True).start()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"{n} windows, {sum(match.built(k) for k in range(n))} built; the match is at {url}, "
          f"posed as it is watched; Ctrl+C stops it", file=sys.stderr)
    if not os.environ.get("TRACKVIZ_NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped: the windows posed so far stay for next time", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("parquet", type=Path, help="a TRACAB TF15 skeleton file")
    p.add_argument("--start", type=int, help="first TRACAB frame of a clip")
    p.add_argument("--seconds", type=float, help="a clip this long, in one file")
    p.add_argument("--fps", type=int, help="the frame rate, when neither file gives it")
    p.add_argument("--meta", type=Path, help="the match's metadata file (default: the one next "
                   "to the skeletons)")
    p.add_argument("--kits", type=Path, help="a JSON file of kits (kits.example.json), or a "
                   "library of named kits from the kit designer (default: kits.json beside "
                   "this script, when there is one)")
    p.add_argument("--home", help="the home side's kit, by its name in the --kits library")
    p.add_argument("--away", help="the away side's kit, by its name in the --kits library")
    p.add_argument("--officials", help="the officials' kit, by its name in the --kits library")
    p.add_argument("--template", type=Path, help="a page trackviz wrote, to take its avatar from")
    p.add_argument("--out", type=Path, default=HERE / "tracab-viewer.html")
    p.add_argument("--live", action="store_true", help="serve the match and pose each window "
                   "when it is first watched, instead of every window before")
    p.add_argument("--port", type=int, default=8766, help="--live's port (0: any free one)")
    args = p.parse_args()
    t_start = time.perf_counter()

    meta = tracab.metadata(args.parquet)
    meta_path = args.meta or tracab.find_match_info(args.parquet)
    info = tracab.read_match_info(meta_path) if meta_path else None
    print(f"match metadata: {meta_path or 'none found'}", file=sys.stderr)
    if args.kits is None and (HERE / "kits.json").is_file():
        args.kits = HERE / "kits.json"
    names = (info.teams.get(1), info.teams.get(0)) if info and info.teams else (None, None)
    kits = (merged(KITS, chosen_kits(json.loads(args.kits.read_text(encoding="utf-8")),
                                     args.home, args.away, args.officials, names))
            if args.kits else KITS)
    print(f"kits: {args.kits or 'build.py defaults'}", file=sys.stderr)
    check_kits(kits)
    fps = args.fps or (info.fps if info else None) or meta.get("framerate")
    if not isinstance(fps, int):
        raise SystemExit("no frame rate in the metadata: give it with --fps")

    tpl = template(args.template)
    rig = Rig(tpl["avatar"])
    ctx = {"rig": rig, "fps": fps, "rest": rest_segments(rig), "net": corrective_net(tpl["avatar"]),
           "proportions": {}, "ids": {}, "ground": {}}
    file_first, file_last = frame_range(args.parquet)
    periods = dict(info.periods) if info and info.periods else {}
    if not periods:
        periods = {1: (file_first, file_last)}
    periods = {k: (max(a, file_first), min(b, file_last)) for k, (a, b) in periods.items()
               if b >= file_first and a <= file_last}
    if args.start is not None or args.seconds is not None:
        start = args.start if args.start is not None else periods[min(periods)][0]
        last = start + round((args.seconds or 60) * fps) - 1
        spans = [(pid, max(a, start), min(b, last)) for pid, (a, b) in sorted(periods.items())
                 if a <= last and b >= start]
    else:
        spans = [(pid, a, b) for pid, (a, b) in sorted(periods.items())]
    ctx["clock0"] = lambda period, f0: round(
        (f0 - periods.get(period, (f0,))[0]) / fps + PERIOD_CLOCK.get(period, 0), 2)

    inline = args.seconds is not None
    folder = None if inline else args.out.with_suffix("")
    sign = signature(args.parquet, meta_path, fps, kits, tpl) + "|" + hashlib.sha256(
        json.dumps(spans).encode()).hexdigest()[:16]
    lay = None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        book = folder / "layout.json"
        old = json.loads(book.read_text(encoding="utf-8")) if book.is_file() else None
        if old and old.get("signature") == sign:
            lay = old["layout"]
        else:
            if any(folder.glob("w_*.bin")):
                print("the skeletons, metadata, keepers or WINDOWS_VERSION changed: "
                      "posing every window anew", file=sys.stderr)
            for f in [*folder.glob("w_*.bin"), *folder.glob("w_*.part"), folder / "fits.json",
                      folder / "cache.json"]:
                f.unlink(missing_ok=True)
    if lay is None:
        t0 = time.perf_counter()
        lay = layout(args.parquet, spans, WINDOW_S * fps, info, kits)
        print(f"laid out {len(lay['windows'])} windows in {time.perf_counter() - t0:.0f} s",
              file=sys.stderr)
        if folder is not None:
            save_json(folder / "layout.json", {"signature": sign, "layout": lay})
    if not lay["windows"]:
        raise SystemExit("no frames with 11 a side in the range")
    if lay["skipped"]:
        print(f"{lay['skipped']} frames left out: not 11 a side on the pitch", file=sys.stderr)
    match = Match(args.parquet, folder, ctx, lay, sign)

    metas, t = [], 0.0
    bounds_by_period: dict[int, list[float]] = {}
    for w in lay["windows"]:
        f, k = w["frames"], w["number"]
        end = w["f0"] + f - 1 if w["ends"] else w["f0"] + f
        m = {"number": k, "period": w["period"], "f0": w["f0"], "frames": f, "pose_frames": f,
             "offset": 0.0, "clock0": ctx["clock0"](w["period"], w["f0"]),
             "players": [pid for _, pid in w["slots"]], "end": end,
             "build": [w["f0"], w["f0"] + f - 1], "t0": round(t, 2), "dur": (end - w["f0"]) / fps}
        if inline:
            m["file"], m["inline"] = None, base64.b64encode(match.make(k)).decode()
        else:
            m["file"], m["inline"] = f"{folder.name}/w_{k:03d}.bin", None
        metas.append(m)
        lo_hi = bounds_by_period.setdefault(m["period"], [m["t0"], m["t0"]])
        lo_hi[1] = round(t + m["dur"], 2)
        t += m["dur"]
    home_kit, away_kit = kits["home"], kits["away"]
    sheet = {"home": kit(home_kit, False), "away": kit(away_kit, False),
             "keepers": {"home": kit({**home_kit, **home_kit["keeper"]}, True),
                         "away": kit({**away_kit, **away_kit["keeper"]}, True)},
             "officials": kit(kits["officials"], False)}
    teams = info.teams if info and info.teams else {}
    home, away = teams.get(1, "Home"), teams.get(0, "Away")
    length, width = pitch(meta, info)
    date = ""
    if meta_path and Path(meta_path).suffix == ".xml":
        import xml.etree.ElementTree as ET
        el = ET.fromstring(Path(meta_path).read_bytes()).find(".//match")
        date = (el.get("dtDate") or "")[:10] if el is not None else ""
    data = {"title": f"{home} – {away}",
            "match": {"id": (info.game_id if info and info.game_id else 0), "home": home,
                      "away": away, "date": date or "2000-01-01", "competition": "TRACAB",
                      "pitch": [length, width], "fps": fps, "pose_fps": fps},
            "kits": sheet, **{k: tpl[k] for k in KEEP},
            "players": lay["players"],
            "windows": metas,
            "periods": [{"period": k, "t0": v[0], "t1": v[1]} for k, v in bounds_by_period.items()],
            "bands": [], "score0": [0, 0], "marks": [], "panel": [], "presets": [],
            "kit_marks": {"home": sheet["home"]["shirt"], "away": sheet["away"]["shirt"]}}
    write_page(args.out, data)
    if args.live and folder is not None:
        return serve_live(match, args.out, args.port)
    n = len(metas)
    if folder is not None:
        have = sum(match.built(k) for k in range(n))
        if have:
            print(f"{have} of {n} windows already posed, in {folder}", file=sys.stderr)
        for k in range(n):
            match.ensure(k)
    total = (sum(len(m["inline"]) * 3 // 4 for m in metas) if inline else
             sum(match.file(k).stat().st_size for k in range(n)))
    print(f"{args.out}: {n} windows, {t / 60:.1f} min of play, {total / 1e6:.1f} MB of "
          f"windows{' inline' if inline else f' in {folder}'}; "
          f"{time.perf_counter() - t_start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
