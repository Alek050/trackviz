"""Whether the drawn arms and trunk do what the provider's pose does, over the measured bodies of
a 3D window: how far the arm opens from the trunk, how far the elbow bends and how far the
shoulder line turns from the hip line about the vertical, in the pose as the fit sees it (its
centred filter) and in the body as drawn, by the body's speed. A motion prior for the trunk and
the arms would have to correct what this reads as a gap. It reads the arrays
`prototypes/viewer3d/check_realism.py --save` keeps.

    python docs/research/checks/render3d_arms.py ARRAYS.npz
"""
import sys

import numpy as np

from trackviz import avatar
from trackviz.pose import JOINTS

d = dict(np.load(sys.argv[1], allow_pickle=True))
names, k, n = [str(x) for x in d["names"]], d["k"], d["n"]
order = np.lexsort((k, n))
seen = np.empty_like(d["body"])
seen[order] = avatar.smooth(d["body"][order], k[order], n[order])
drawn = d["joints_drawn"][k, n]
speed = np.linalg.norm(d["velocity"][k, n], axis=-1)


def pose(name: str) -> np.ndarray:
    return seen[:, JOINTS.index(name)]


def body(name: str) -> np.ndarray:
    return drawn[:, names.index(name)]


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1),
                                       1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def twist(shoulders: np.ndarray, hips: np.ndarray) -> np.ndarray:
    """How far the shoulder line is turned from the hip line about the vertical, degrees."""
    turn = np.arctan2(shoulders[:, 1], shoulders[:, 0]) - np.arctan2(hips[:, 1], hips[:, 0])
    return np.abs(np.degrees(np.arctan2(np.sin(turn), np.cos(turn))))


down = ((pose("lHip") + pose("rHip")) - (pose("lShoulder") + pose("rShoulder")),
        (body("l_upleg") + body("r_upleg")) - (body("l_uparm") + body("r_uparm")))
READ = {
    "the arm's opening from the trunk": (
        np.r_[tuple(angle(pose(f"{s}Elbow") - pose(f"{s}Shoulder"), down[0]) for s in "lr")],
        np.r_[tuple(angle(body(f"{s}_lowarm") - body(f"{s}_uparm"), down[1]) for s in "lr")]),
    "the elbow's bend": (
        np.r_[tuple(angle(pose(f"{s}Elbow") - pose(f"{s}Shoulder"),
                          pose(f"{s}Wrist") - pose(f"{s}Elbow")) for s in "lr")],
        np.r_[tuple(angle(body(f"{s}_lowarm") - body(f"{s}_uparm"),
                          body(f"{s}_wrist") - body(f"{s}_lowarm")) for s in "lr")]),
    "the trunk's twist": (
        twist(pose("lShoulder") - pose("rShoulder"), pose("lHip") - pose("rHip")),
        twist(body("l_uparm") - body("r_uparm"), body("l_upleg") - body("r_upleg"))),
}
print(f"{len(k)} measured bodies of {len(np.unique(n))} players; degrees, the smoothed pose and "
      f"the body as drawn")
for pace, keep in (("every body", speed >= 0), ("under 2 m/s", speed < 2),
                   ("2 to 4 m/s", (speed >= 2) & (speed < 4)), ("4 m/s or more", speed >= 4)):
    for label, (given, shown) in READ.items():
        ok = np.tile(keep, len(given) // len(keep)) & np.isfinite(given) & np.isfinite(shown)
        a, b = given[ok], shown[ok]
        print(f"{pace:14s} {label:33s} n={ok.sum():5d}: the pose a median {np.median(a):5.1f} "
              f"(p90 {np.percentile(a, 90):5.1f}), drawn {np.median(b):5.1f} (p90 "
              f"{np.percentile(b, 90):5.1f}); drawn less the pose a median "
              f"{np.median(b - a):+4.1f}, correlated {np.corrcoef(a, b)[0, 1]:.2f}")
