"""Where the fitted heads point in elevation, and what `trackviz.vision`'s field in elevation
says of the ball there. Exploratory, on the windows whose arrays
`prototypes/viewer3d/check_realism.py --save` keeps, with no GPU.

For every fitted body-frame: the gaze's pitch as the page aims the player's view, and the ball's
elevation seen from the eyes against the field's bounds, UP over and DOWN under. Counted where
the ball lies inside the model's 120 degree wedge, since outside it the field in elevation
decides nothing. The head's pitch follows the joints by a fixed angle (`head_pitch.py`), so its
level is not validated: how far the ball sits over the gaze past FAR_M is what says so, and the
bounds are read three ways, about the head as fitted, which is the model's, about the horizon,
and about the head raised by that much.

    python docs/research/checks/vision_vertical.py ARRAYS.npz [ARRAYS.npz ...] [--figure PNG]
"""
import argparse
from pathlib import Path

import numpy as np

from head_pitch import EYES, rest_head, turn
from trackviz import avatar, vision

UP, DOWN = vision.VERTICAL_UP_DEG, vision.VERTICAL_DOWN_DEG
FAR_M, HIGH_M = 5.0, 2.0


def window(path: str, local: np.ndarray, at_rest: np.ndarray, figure: str | None) -> None:
    """One window's kept arrays: where its fitted heads point and what the bounds say of its
    ball, printed, and drawn in `figure` when one is given."""
    d = dict(np.load(path, allow_pickle=True))
    names, k, n = [str(x) for x in d["names"]], d["k"], d["n"]
    placed = d["joints_drawn"].astype(float)[k, n]
    eyes = np.stack([placed[:, names.index(e)] for e in EYES], 1)
    gaze = turn(local, eyes - placed[:, None, names.index("c_head")]) @ at_rest
    yaw = np.arctan2(gaze[:, 1], gaze[:, 0])
    pitch = np.degrees(np.arctan2(gaze[:, 2], np.hypot(gaze[:, 0], gaze[:, 1])))
    eye = eyes.mean(1)
    print(f"{Path(path).name}: {len(k)} fitted body-frames; eyes {np.median(eye[:, 2]):.2f} m "
          f"over the turf at the median; gaze pitch p10 / median / p90 "
          f"{np.percentile(pitch, 10):+.1f} / {np.median(pitch):+.1f} / "
          f"{np.percentile(pitch, 90):+.1f} deg, {(pitch > 0).mean():.0%} of them over the horizon")
    to = d["drawn"][k] - eye
    flat = np.hypot(to[:, 0], to[:, 1])
    elevation = np.degrees(np.arctan2(to[:, 2], flat))
    aside = np.arctan2(to[:, 1], to[:, 0]) - yaw
    aside = np.degrees(np.abs(np.arctan2(np.sin(aside), np.cos(aside))))
    wedge = aside <= vision.VISION_ANGLE_DEG / 2
    high = d["drawn"][k, 2] > HIGH_M
    print(f"  the ball inside the wedge on {wedge.sum()} of them ({wedge.mean():.0%}); over "
          f"{HIGH_M:g} m on {high.sum()}, {(high & wedge).sum()} of those in the wedge; its top "
          f"{d['drawn'][:, 2].max():.2f} m")
    far = wedge & (flat > FAR_M)
    over = float(np.median((elevation - pitch)[far]))
    print(f"  past {FAR_M:g} m in the wedge ({far.sum()}): the ball sits a median {over:+.1f} deg "
          f"from the gaze and {np.median(elevation[far]):+.1f} deg from the horizon")
    for axis, angle in (("about the head", elevation - pitch), ("about the horizon", elevation),
                        (f"about the head raised {over:.1f} deg", elevation - pitch - over)):
        out = wedge & ((angle > UP) | (angle < -DOWN))
        print(f"  {axis}, {UP:g} over and {DOWN:g} under: the ball over the field on "
              f"{(wedge & (angle > UP)).sum()}, under it on {(wedge & (angle < -DOWN)).sum()} "
              f"({out.sum() / wedge.sum():.1%} of the wedge's)")
    if figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5))
        a.hist(pitch, np.linspace(-90, 60, 76))
        a.axvline(0, color="k", lw=0.8)
        a.set(xlabel="gaze pitch, degrees (+ over the horizon)", title="Where the head points")
        b.scatter(flat[wedge], elevation[wedge], s=3, alpha=0.4, label="about the horizon")
        b.scatter(flat[wedge], (elevation - pitch)[wedge], s=3, alpha=0.4, label="about the head")
        for bound in (UP, -DOWN):
            b.axhline(bound, color="k", lw=0.6, ls="--")
        b.set(xlabel="eyes to ball across the turf, m", ylabel="the ball's elevation, degrees",
              xscale="log", title="The ball in the wedge, against the field's bounds")
        b.legend()
        fig.tight_layout()
        fig.savefig(figure, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arrays", nargs="+")
    parser.add_argument("--figure", help="draw the first window's pitch and elevations here")
    args = parser.parse_args()
    local, at_rest = rest_head(avatar.Avatar.build("cpu"))
    for i, path in enumerate(args.arrays):
        window(path, local, at_rest, args.figure if i == 0 else None)


if __name__ == "__main__":
    main()
