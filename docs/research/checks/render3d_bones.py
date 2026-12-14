"""Whether the pose keeps a body's bones at one length when a player goes to ground: the length of
each thigh, each shin and the trunk in the joints the fit sees, against the player's own median
standing, for one player frame by frame and for every body of the window by the height of its
hips. A skeleton of fixed bones can follow the joints only where they keep theirs. It reads the
arrays `prototypes/viewer3d/check_realism.py --save` keeps.

    python docs/research/checks/render3d_bones.py ARRAYS.npz "E. Cox" 166 188
"""
import sys

import numpy as np

from trackviz import avatar
from trackviz.pose import JOINTS

d = dict(np.load(sys.argv[1], allow_pickle=True))
who, first, last = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
k, n, body = d["k"], d["n"], d["body"]
order = np.lexsort((k, n))
seen = np.empty_like(body)
seen[order] = avatar.smooth(body[order], k[order], n[order])
BONES = {"thigh L": ("lHip", "lKnee"), "thigh R": ("rHip", "rKnee"), "shin L": ("lKnee", "lAnkle"),
         "shin R": ("rKnee", "rAnkle"), "trunk": ("neck", "midHip"),
         "shoulders": ("lShoulder", "rShoulder"), "hips": ("lHip", "rHip")}
length = np.stack([np.linalg.norm(seen[:, JOINTS.index(a)] - seen[:, JOINTS.index(b)], axis=-1)
                   for a, b in BONES.values()], 1)
hips = seen[:, JOINTS.index("midHip"), 2]
ratio = np.full_like(length, np.nan)
for s in np.unique(n):
    mine = n == s
    up = mine & (hips > 0.75)
    if up.sum() >= 10:
        ratio[mine] = length[mine] / np.nanmedian(length[up], 0)
slot = [str(x) for x in d["name"]].index(who)
print(f"{who}: each bone's length in the pose over his own median standing (hips over 75 cm)")
print("frame hips_cm  " + "  ".join(f"{b:>9s}" for b in BONES))
for i in np.flatnonzero(n == slot)[np.argsort(k[n == slot])]:
    if first <= k[i] <= last:
        print(f"{k[i]:5d} {hips[i] * 100:7.0f}  " + "  ".join(f"{r:9.2f}" for r in ratio[i]))
legs = ratio[:, :4]
for label, mask in (("hips under 55 cm", hips < 0.55), ("hips 55 to 75 cm", (hips >= 0.55)
                                                         & (hips <= 0.75)),
                    ("hips over 75 cm", hips > 0.75)):
    r = legs[mask]
    print(f"{label}: {mask.sum()} bodies; thighs and shins at a median {np.nanmedian(r):.2f} of "
          f"their standing length, {np.nanmean((r < 0.8) | (r > 1.2)):.0%} of them over a fifth "
          f"off, {np.nanmean((r < 0.6) | (r > 1.4)):.0%} over two fifths off; the trunk a median "
          f"{np.nanmedian(ratio[mask, 4]):.2f}, {np.nanmean(np.abs(ratio[mask, 4] - 1) > 0.2):.0%} "
          f"over a fifth off")
