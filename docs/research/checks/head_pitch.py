"""How far the 3D view's pitch sits from the joints'. For each fitted player-frame of a window, the
gaze of the avatar's head, as the page aims the player's view (the head bone turned from rest and
applied to the way the body faces at rest, with world up and no roll), against the line from the ear
midpoint to the nose, on the raw joints and then on the smoothed joints the fit sees.

It reads the arrays `prototypes/viewer3d/check_realism.py --save` keeps, which hold where each joint
is drawn and not how it turns, so the head's turn is recovered from its two eyes, which no
proportion of MHR moves in the head's frame; how far the eyes sit from that turn is printed. The yaw
comes first, as `prototypes/viewer3d/check_head.py` reads it off the fit on the GPU, and is the
recovery's control.

The gaze is one direction in the head's frame, and the fit lays the avatar's nose and ears on the
provider's with one offset each over the window, so the gaze keeps a fixed angle to the ear-to-nose
line whatever the head does. The pitch is read as that angle, the median of the signed difference,
and the spread about it, which is how far the view's pitch moves apart from the joints'; the spread
of the joints' own pitch about its median is printed beside it, as what a view that did not follow
the head would miss by.

    python docs/research/checks/head_pitch.py ARRAYS.npz [ARRAYS.npz ...]
"""
import sys
from pathlib import Path

import numpy as np

from trackviz import avatar, orientation, pose

EYES = ("l_eye", "r_eye")
OVER_DEG = 45.0


def rest_head(av: avatar.Avatar) -> tuple[np.ndarray, np.ndarray]:
    """The eyes' places in the head's frame at rest (2, 3), and the gaze at rest in that frame (3,),
    the way the body faces at rest (-y, `trackviz.avatar`)."""
    rest = av.rest.cpu().numpy().astype(float)
    inv = np.linalg.inv(rest[av.names.index("c_head")])
    eyes = np.stack([inv[:3, :3] @ rest[av.names.index(e), :3, 3] + inv[:3, 3] for e in EYES])
    return eyes, inv[:3, :3] @ np.array([0.0, -1.0, 0.0])


def turn(local: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """(B, 3, 3) the rotation taking the head-frame vectors `local` (2, 3) closest to `drawn`
    (B, 2, 3), each with their cross product as a third pair (Kabsch)."""
    a = np.concatenate([local, np.cross(local[0], local[1])[None]])
    b = np.concatenate([drawn, np.cross(drawn[:, 0], drawn[:, 1])[:, None]], 1)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("ij,bik->bjk", a, b))
    flip = np.ones((len(b), 3))
    flip[:, 2] = np.sign(np.linalg.det(np.einsum("bij,bjk->bik", vt.transpose(0, 2, 1),
                                                 u.transpose(0, 2, 1))))
    return np.einsum("bij,bj,bkj->bik", vt.transpose(0, 2, 1), flip, u)


def degrees_apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees between unit vectors, by the chord: the arccos of a dot product near 1 reads
    float32's rounding as an angle."""
    chord = np.linalg.norm(a - b, axis=-1)
    return np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))


def head_line(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yaw and pitch, radians, of the line from the ear midpoint to the nose (B, 29, 3)."""
    nose, lear, rear = (joints[:, pose.JOINTS.index(j)] for j in ("nose", "lEar", "rEar"))
    line = nose - (lear + rear) / 2
    yaw = orientation.head_yaw(nose[:, 0], nose[:, 1], lear[:, 0], lear[:, 1], rear[:, 0],
                               rear[:, 1])
    return yaw, np.arctan2(line[:, 2], np.hypot(line[:, 0], line[:, 1]))


def spread(x: np.ndarray) -> str:
    return (f"median {np.median(x):.1f}, p90 {np.percentile(x, 90):.1f}, "
            f"p99 {np.percentile(x, 99):.1f}, max {x.max():.1f} deg")


def window(path: str, local: np.ndarray, at_rest: np.ndarray) -> None:
    d = dict(np.load(path, allow_pickle=True))
    names, k, n, body = [str(x) for x in d["names"]], d["k"], d["n"], d["body"]
    if not d["measured"][k, n].all():
        raise ValueError(f"{path}: a fitted row is not a measured body")
    placed = d["joints_drawn"].astype(float)[k, n]
    head = placed[:, names.index("c_head")]
    drawn = np.stack([placed[:, names.index(e)] - head for e in EYES], 1)
    r = turn(local, drawn)
    off = np.concatenate([degrees_apart(
        r @ (local[i] / np.linalg.norm(local[i])),
        drawn[:, i] / np.linalg.norm(drawn[:, i], axis=-1, keepdims=True)) for i in range(2)])
    gaze = r @ at_rest
    yaw, pitch = np.arctan2(gaze[:, 1], gaze[:, 0]), np.arctan2(gaze[:, 2],
                                                                np.hypot(gaze[:, 0], gaze[:, 1]))
    print(f"{Path(path).name}: {len(k)} fitted player-frames of {len(np.unique(n))} players; the "
          f"eyes sit off the recovered turn by at most {off.max():.4f} deg")
    by_player = np.lexsort((k, n))
    smoothed = np.empty_like(body)
    smoothed[by_player] = avatar.smooth(body[by_player], k[by_player], n[by_player])
    for label, joints in (("raw joints", body), ("smoothed joints", smoothed)):
        their_yaw, their_pitch = head_line(joints)
        seen = np.isfinite(their_yaw) & np.isfinite(their_pitch)
        yaw_err = np.degrees(orientation.angular_error(yaw[seen], their_yaw[seen]))
        signed = np.degrees(pitch[seen] - their_pitch[seen])
        angle = np.median(signed)
        about = np.abs(signed - angle)
        theirs = np.degrees(their_pitch[seen])
        print(f"  against the {label}, {seen.sum()} player-frames")
        print(f"    yaw: {spread(yaw_err)}; {(yaw_err > OVER_DEG).sum()} over {OVER_DEG:.0f} deg")
        print(f"    pitch: the gaze sits {angle:+.1f} deg from the ear-to-nose line (median signed "
              f"difference, + above); about that angle {spread(about)}; "
              f"{(about > OVER_DEG).sum()} over {OVER_DEG:.0f} deg")
        print(f"    pitch with no angle taken off: {spread(np.abs(signed))}")
        print(f"    the joints' own pitch: median {np.median(theirs):+.1f} deg, and about it "
              f"{spread(np.abs(theirs - np.median(theirs)))}")


def main() -> None:
    local, at_rest = rest_head(avatar.Avatar.build("cpu"))
    for path in sys.argv[1:]:
        window(path, local, at_rest)


if __name__ == "__main__":
    main()
