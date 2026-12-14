"""One player of a 3D window where he goes to ground: the provider's pose as it comes against the
body drawn, frame by frame, as stick figures from two sides, and per frame whether the pose is
measured, how rigid its row is (`trackviz.avatar.rigid`), its shoulder and hip widths, how far the
trunk leans in the pose and as drawn, and the drawn pelvis and head heights. It reads the arrays
`prototypes/viewer3d/check_realism.py --save` keeps, and is what
`render3d_motion.deviation-2026-11-20.md` measures the goalkeeper with.

    python docs/research/checks/render3d_ground.py ARRAYS.npz FIGURE.png "E. Cox" 158 190
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trackviz import avatar
from trackviz.pose import JOINTS

d = dict(np.load(sys.argv[1], allow_pickle=True))
who, first, last = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
s = [str(x) for x in d["name"]].index(who)
names, placed, measured = [str(x) for x in d["names"]], d["joints_drawn"], d["measured"]
k, n = d["k"], d["n"]
P = len(measured)
raw = np.full((P, 29, 3), np.nan)
raw[k[n == s]] = d["body"][n == s]
rigid = np.full(P, np.nan)
rigid[k[n == s]] = avatar.rigid(d["body"], n)[n == s]
POSE = [("lShoulder", "rShoulder"), ("lShoulder", "lElbow"), ("lElbow", "lWrist"),
        ("rShoulder", "rElbow"), ("rElbow", "rWrist"), ("lHip", "rHip"), ("lHip", "lKnee"),
        ("lKnee", "lAnkle"), ("rHip", "rKnee"), ("rKnee", "rAnkle"), ("neck", "midHip"),
        ("neck", "nose")]
BODY = [("l_uparm", "r_uparm"), ("l_uparm", "l_lowarm"), ("l_lowarm", "l_wrist"),
        ("r_uparm", "r_lowarm"), ("r_lowarm", "r_wrist"), ("l_upleg", "r_upleg"),
        ("l_upleg", "l_lowleg"), ("l_lowleg", "l_foot"), ("r_upleg", "r_lowleg"),
        ("r_lowleg", "r_foot"), ("c_neck", "root"), ("c_neck", "c_head")]
j, b = JOINTS.index, names.index


def width(a: str, c: str) -> np.ndarray:
    return np.linalg.norm(raw[:, j(a)] - raw[:, j(c)], axis=-1)


sh, hp = width("lShoulder", "rShoulder"), width("lHip", "rHip")
trunk_raw = np.linalg.norm(raw[:, j("neck")] - raw[:, j("midHip")], axis=-1)
trunk = np.linalg.norm(placed[:, s, b("c_neck")] - placed[:, s, b("root")], axis=-1)
lean = np.degrees(np.arccos((placed[:, s, b("c_neck"), 2] - placed[:, s, b("root"), 2]) / trunk))
lean_raw = np.degrees(np.arccos((raw[:, j("neck"), 2] - raw[:, j("midHip"), 2]) / trunk_raw))
print(f"{who}: measured on {int(measured[:, s].sum())} of {P} pose frames; median widths in the "
      f"pose, shoulders {np.nanmedian(sh) * 100:.1f} cm, hips {np.nanmedian(hp) * 100:.1f} cm")
print("frame meas rigid  shoulders hips  trunk(pose) lean(pose) lean(drawn) pelvis head  lift")
for f in range(first, last + 1):
    print(f"{f:5d} {int(measured[f, s]):4d} {rigid[f]:5.2f} {sh[f] * 100:9.1f} {hp[f] * 100:5.1f} "
          f"{trunk_raw[f] * 100:10.1f} {lean_raw[f]:10.0f} {lean[f]:11.0f} "
          f"{placed[f, s, b('root'), 2] * 100:6.0f} {placed[f, s, b('c_head'), 2] * 100:4.0f} "
          f"{d['lift'][f, s] * 100:5.1f}")

frames = list(range(first, last + 1, 2))
fig, ax = plt.subplots(2, len(frames), figsize=(1.6 * len(frames), 5.2), sharex=True, sharey=True)
for c, f in enumerate(frames):
    for r, axis in enumerate((0, 1)):
        a = ax[r, c]
        mid = (raw[f, j("lHip")] + raw[f, j("rHip")]) / 2
        for u, v in POSE:
            p, q = raw[f, j(u)] - mid * [1, 1, 0], raw[f, j(v)] - mid * [1, 1, 0]
            a.plot([p[axis], q[axis]], [p[2], q[2]], c="0.55", lw=1.6)
        root = placed[f, s, b("root")] * [1, 1, 0]
        for u, v in BODY:
            p, q = placed[f, s, b(u)] - root, placed[f, s, b(v)] - root
            a.plot([p[axis], q[axis]], [p[2], q[2]], c="tab:red", lw=1.0)
        a.axhline(0, c="tab:green", lw=0.6)
        a.set_aspect("equal")
        a.set_xlim(-1.1, 1.1)
        a.set_ylim(-0.3, 2.0)
        a.set_xticks([])
        if r == 0:
            a.set_title(f"{f}{'' if measured[f, s] else ' *'}\nrigid {rigid[f]:.2f}", fontsize=7)
ax[0, 0].set_ylabel("height, m (seen along y)")
ax[1, 0].set_ylabel("height, m (seen along x)")
fig.suptitle(f"{who}: grey the provider's pose as it comes, red the body drawn; * no pose",
             fontsize=9)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=110)
