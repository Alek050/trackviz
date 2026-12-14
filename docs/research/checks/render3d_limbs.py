"""How fast the drawn thighs, shins and arms turn between two pose frames, in space, over the
measured bodies of a 3D window: percentiles, the fastest steps and whose they are, the fastest
round each kick, and the same for the provider's pose after the fit's smoothing, as the reference
of what the data holds. It reads the arrays `prototypes/viewer3d/check_realism.py --save` keeps,
and is what `render3d_motion.deviation-2026-11-20.md` reads the limbs' turns with.

    python docs/research/checks/render3d_limbs.py ARRAYS.npz
"""
import sys

import numpy as np

from trackviz import avatar
from trackviz.pose import JOINTS

d = dict(np.load(sys.argv[1], allow_pickle=True))
names, who = [str(x) for x in d["names"]], [str(x) for x in d["name"]]
J, measured = d["joints_drawn"].astype(float), d["measured"]
P, N = measured.shape
k, n = d["k"], d["n"]
order = np.lexsort((k, n))
seen = np.empty_like(d["body"])
seen[order] = avatar.smooth(d["body"][order], k[order], n[order])
pose = np.full((P, N, 29, 3), np.nan)
pose[k, n] = seen
both = measured[1:] & measured[:-1]
kicks = {(int(s), int(c)) for s, c, _ in d["kicks"]}


def rate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(P-1, N) degrees a second the segment from a to b turns in space, by the chord."""
    line = b - a
    line = line / np.linalg.norm(line, axis=-1, keepdims=True)
    chord = np.linalg.norm(np.diff(line, axis=0), axis=-1)
    return np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1))) * 25


SEGMENTS = {"thigh": (("l_upleg", "l_lowleg", "lHip", "lKnee"), ("r_upleg", "r_lowleg", "rHip",
                                                                 "rKnee")),
            "shin": (("l_lowleg", "l_foot", "lKnee", "lAnkle"), ("r_lowleg", "r_foot", "rKnee",
                                                                 "rAnkle")),
            "upper arm": (("l_uparm", "l_lowarm", "lShoulder", "lElbow"),
                          ("r_uparm", "r_lowarm", "rShoulder", "rElbow")),
            "forearm": (("l_lowarm", "l_wrist", "lElbow", "lWrist"),
                        ("r_lowarm", "r_wrist", "rElbow", "rWrist"))}
for label, sides in SEGMENTS.items():
    drawn = np.maximum(*(rate(J[:, :, names.index(a)], J[:, :, names.index(b)])
                         for a, b, _, _ in sides))
    given = np.fmax(*(rate(pose[:, :, JOINTS.index(a)], pose[:, :, JOINTS.index(b)])
                      for _, _, a, b in sides))
    drawn = np.where(both, drawn, 0.0)
    top = np.dstack(np.unravel_index(np.argsort(drawn.ravel())[::-1][:8], drawn.shape))[0]
    near = [any(s == nn and abs(c - (kk + 1)) <= 4 for s, c in kicks) for kk, nn in top]
    print(f"{label}: drawn p50 {np.percentile(drawn[both], 50):.0f}, p99 "
          f"{np.percentile(drawn[both], 99):.0f}, p99.9 {np.percentile(drawn[both], 99.9):.0f}, "
          f"max {drawn.max():.0f} deg/s; the smoothed pose p99 "
          f"{np.nanpercentile(given[both], 99):.0f}, p99.9 "
          f"{np.nanpercentile(given[both], 99.9):.0f}, max {np.nanmax(given[both]):.0f}")
    print("   fastest drawn: " + "; ".join(
        f"{who[nn]} {kk + 1} {drawn[kk, nn]:.0f}{' (kick)' if kick else ''}"
        for (kk, nn), kick in zip(top, near)))
    for s, c in sorted(kicks):
        span = slice(max(c - 4, 0), c + 4)
        print(f"   round the kick of {who[s]} at {c}: drawn up to {drawn[span, s].max():.0f}, "
              f"the smoothed pose up to {np.nanmax(given[span, s]):.0f}")
    for cap in (800, 1000, 1200, 1500):
        print(f"   steps over {cap} deg/s: {(drawn > cap).sum()} of {both.sum()}")
