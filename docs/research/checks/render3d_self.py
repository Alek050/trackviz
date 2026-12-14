"""How far a body's legs pass through one another, over the bodies of a 3D window as drawn: per
band of the leg (`trackviz.avatar.LEG_BANDS`), how deep a vertex of one leg lies under the skin of
the other, over the measured bodies and the estimated ones, from the feet up band by band, by the
body's speed, and the bodies that cross deepest. The line of
`prototypes/viewer3d/check_realism.py` that reads a body against itself takes its bands and its
threshold from this reading of the clip (`render3d_self.prereg.md`). It reads the arrays
`check_realism.py --save` keeps.

    python docs/research/checks/render3d_self.py ARRAYS.npz [--figure PNG]
"""
import argparse

import numpy as np

from trackviz.avatar import LEG_BANDS

LEVELS_CM = (1, 2, 3, 5)
PACES = (("under 2 m/s", 0.0, 2.0), ("2 to 4 m/s", 2.0, 4.0), ("4 m/s or more", 4.0, np.inf))
SEEN = 3                                            # the feet, the shins and the knees

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("arrays", help="the .npz check_realism.py --save keeps")
parser.add_argument("--figure", help="draw the reading into this PNG")
args = parser.parse_args()
d = dict(np.load(args.arrays, allow_pickle=True))
deep, measured = d["through"] * 100, d["measured"].astype(bool)      # (P, N, bands), cm
speed = np.linalg.norm(d["velocity"], axis=-1)


def row(label: str, x: np.ndarray) -> None:
    if not x.size:
        print(f"{label:34s} n=    0")
        return
    over = ", ".join(f"{(x > c).sum():5d} over {c} cm" for c in LEVELS_CM)
    print(f"{label:34s} n={x.size:5d}: p50 {np.median(x):5.2f}, p99 {np.percentile(x, 99):5.2f}, "
          f"max {x.max():5.2f} cm; {over}")


for who, keep in (("measured", measured), ("estimated", ~measured)):
    print(f"── {who} bodies, each band of the leg ──")
    for b, band in enumerate(LEG_BANDS):
        row(band, deep[keep][:, b])
    print(f"── {who} bodies, from the feet up to a band ──")
    for b in range(1, len(LEG_BANDS)):
        row(f"up to the {LEG_BANDS[b]}", deep[keep][:, :b + 1].max(-1))
seen = deep[..., :SEEN].max(-1)
print(f"── measured bodies, up to the {LEG_BANDS[SEEN - 1]}, by the body's speed ──")
for label, lo, hi in PACES:
    row(label, seen[measured & (speed >= lo) & (speed < hi)])
print(f"── the deepest crossings up to the {LEG_BANDS[SEEN - 1]}, a line a player ──")
for n in np.argsort(-seen.max(0))[:8]:
    f = int(seen[:, n].argmax())
    frames = np.flatnonzero(seen[:, n] > LEVELS_CM[1])
    print(f"{d['name'][n]!s:22s} {seen[f, n]:5.2f} cm on pose frame {f}, in the "
          f"{LEG_BANDS[int(deep[f, n, :SEEN].argmax())]}, "
          f"{'measured' if measured[f, n] else 'estimated'}; over {LEVELS_CM[1]} cm on "
          f"{len(frames)} frames, {int(measured[frames, n].sum())} of them measured")

if args.figure:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4))
    width = 0.8 / len(LEVELS_CM)
    for i, c in enumerate(LEVELS_CM):
        left.bar(np.arange(len(LEG_BANDS)) + i * width, (deep[measured] > c).mean(0) * 100, width,
                 label=f"over {c} cm", color=plt.cm.Reds(0.35 + 0.2 * i))
    left.set_xticks(np.arange(len(LEG_BANDS)) + 0.3, [b.replace(", ", "\n") for b in LEG_BANDS],
                    fontsize=8)
    left.set_ylabel("% of the measured bodies")
    left.set_title(f"A leg under the other's skin, by band: {measured.sum()} measured bodies",
                   loc="left", fontsize=10)
    left.legend(frameon=False)
    worst = int(seen.max(0).argmax())
    right.plot(seen, color="0.8", lw=0.7)
    right.plot(seen[:, worst], color="C3", lw=1.8, label=str(d["name"][worst]))
    right.set_xlabel("pose frame")
    right.set_ylabel(f"cm, up to the {LEG_BANDS[SEEN - 1]}")
    right.set_title("Every player, frame by frame", loc="left", fontsize=10)
    right.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.figure, dpi=110)
