"""Where the fit leaves a leg far from the provider's pose, over windows of one match and over
variants of the fit: per window and variant, how far the fitted knees and ankles sit from the
joints the fit sees on the bodies low to the ground and on the rest, the share of them over FAR_M
from the provider's joints by the weight the fit gave them, every keypoint's residual, the
fastest turns of a fitted thigh or shin against the same in the pose the fit sees (a tremble
shows there), and with --episodes each stretch of frames where a player's leg sits far, with
what he is doing. The windows are the viewer's clip or, with `shots`, one round every other
possession of the match that ends in a shot, BEFORE frames before it and AFTER after. A variant
sets constants of `trackviz.avatar` for one fit, `rigid:1` taking every row as a rigid body.
Only the fit runs, on the GPU, with the machine free.

    python docs/research/checks/render3d_legs.py 1996435 --windows shots --episodes
    python docs/research/checks/render3d_legs.py 1996435 --variants "now=" "loose=HELD:0;SMOOTH:0"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prototypes" / "viewer3d"))
from extract_pose import CLIP  # noqa: E402

from trackviz import avatar, kit, pose  # noqa: E402
from trackviz.io import skillcorner as sc  # noqa: E402
from trackviz.pose import JOINTS  # noqa: E402
from trackviz.viewer import Window  # noqa: E402
from trackviz.viewer.data import at_pose, bodies, kicks_of, touches, tracking  # noqa: E402

FAR_M, DOWN_M, LOW, BEFORE, AFTER = 0.20, 0.55, 0.25, 60, 16
COCO = list(avatar.COCO.values())
LEGS = [COCO.index(x) for x in ("lKnee", "rKnee", "lAnkle", "rAnkle")]
SEGMENTS = (("l_upleg", "l_lowleg", "lHip", "lKnee"), ("r_upleg", "r_lowleg", "rHip", "rKnee"),
            ("l_lowleg", "l_foot", "lKnee", "lAnkle"), ("r_lowleg", "r_foot", "rKnee", "rAnkle"))


def turn(a: np.ndarray, b: np.ndarray, chained: np.ndarray) -> np.ndarray:
    """Degrees a second each segment a to b turns between two consecutive rows of one player."""
    line = b - a
    line = line / np.linalg.norm(line, axis=-1, keepdims=True)
    chord = np.linalg.norm(line[1:] - line[:-1], axis=-1)
    return np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))[chained] * pose.POSE_FPS


def inputs(match: sc.Match, ev, joints, w: Window) -> dict:
    _, _, order, xy, _ = tracking(match, w)
    index = {p: i for i, p in enumerate(order)}
    tracked = at_pose(xy, w)
    rows = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                  & joints.pose_frame_id.between(w.p0, w.p0 + w.p - 1)]
    k, n, body, err = bodies(rows, index, tracked, w)
    pp = ev[(ev.frame_end >= w.f0) & (ev.frame_start <= w.f1)
            & (ev.event_type == "player_possession")].sort_values(["frame_start", "event_id"])
    roster = match.roster.set_index("player_id")
    speed = np.linalg.norm(np.gradient(tracked, axis=0), axis=-1) * pose.POSE_FPS
    return {"k": k, "n": n, "body": body, "err": err, "speed": speed[k, n],
            "kicks": kicks_of(touches(pp, index, w), w),
            "name": np.array([roster.short_name[p] for p in order])}


def measure(av, d: dict, label: str, episodes: bool) -> None:
    k, n, body, err = d["k"], d["n"], d["body"], d["err"]
    fitted, residual = av.fit(body, n, k, err, iterations=avatar.ITERATIONS, kicks=d["kicks"])
    with torch.no_grad():
        at = av.forward(fitted)[:, :, :3, 3].cpu().numpy()
    order = np.lexsort((k, n))
    seen = np.empty_like(body)
    seen[order] = avatar.smooth(body[order], k[order], n[order])
    e = err[:, [JOINTS.index(j) for j in COCO]].astype(float)
    weight = (np.nanmedian(np.where(e > 0, e, np.nan)) / e) ** 2
    off = residual
    far, low = off[:, LEGS] > FAR_M, weight[:, LEGS] < LOW
    chained = (n[order][1:] == n[order][:-1]) & (k[order][1:] == k[order][:-1] + 1)
    names = av.names
    drawn = np.concatenate([turn(at[order][:, names.index(a)], at[order][:, names.index(b)],
                                 chained) for a, b, _, _ in SEGMENTS])
    given = np.concatenate([turn(seen[order][:, JOINTS.index(a)], seen[order][:, JOINTS.index(b)],
                                 chained) for _, _, a, b in SEGMENTS])
    ok = np.isfinite(off[:, LEGS])
    gap = np.stack([np.linalg.norm(at[:, names.index(b)] - seen[:, JOINTS.index(j)], axis=-1)
                    for _, b, _, j in SEGMENTS], 1)
    down = seen[:, JOINTS.index("midHip"), 2] < DOWN_M
    if down.any():
        print(f"{label}: knees and ankles off the joints the fit sees, on {down.sum()} bodies "
              f"with the hips under {DOWN_M * 100:.0f} cm a mean {np.nanmean(gap[down]) * 100:.1f} "
              f"cm and {np.nanmean(gap[down] > FAR_M):.0%} over {FAR_M * 100:.0f}; on the other "
              f"{(~down).sum()} a mean {np.nanmean(gap[~down]) * 100:.1f} cm and "
              f"{np.nanmean(gap[~down] > FAR_M):.1%}")
    print(f"{label}: {len(k)} bodies; legs over {FAR_M * 100:.0f} cm {far[ok].mean():.1%} of "
          f"{ok.sum()} ({far[ok & low].mean() if (ok & low).any() else 0:.1%} of "
          f"{(ok & low).sum()} weighed under {LOW}, {far[ok & ~low].mean():.1%} of the rest); "
          f"every keypoint median {np.nanmedian(off) * 100:.2f}, p95 "
          f"{np.nanpercentile(off, 95) * 100:.2f} cm; thigh and shin turns p99 "
          f"{np.percentile(drawn, 99):.0f} and max {drawn.max():.0f} deg/s fitted, "
          f"{np.nanpercentile(given, 99):.0f} and {np.nanmax(given):.0f} in the pose", flush=True)
    if not episodes:
        return
    bad = far.any(1)
    for s in np.unique(n):
        mine = np.flatnonzero(n == s)
        mine = mine[np.argsort(k[mine])]
        frames, flag = k[mine], bad[mine]
        edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < 3:
                continue
            r = mine[a:b]
            print(f"   {d['name'][s]:22s} pose frames {frames[a]:3d}-{frames[b - 1]:3d} "
                  f"({b - a:2d}): leg joints up to {np.nanmax(off[r][:, LEGS]) * 100:3.0f} cm off, "
                  f"their weight a median {np.nanmedian(weight[r][:, LEGS]):.2f}, speed "
                  f"{d['speed'][r].mean():.1f} m/s, hips "
                  f"{np.nanmean(body[r, JOINTS.index('midHip'), 2]) * 100:3.0f} cm up in the pose")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("match", type=int)
    parser.add_argument("--windows", default="clip")
    parser.add_argument("--variants", nargs="*", default=["now="])
    parser.add_argument("--episodes", action="store_true")
    args = parser.parse_args()
    match, ev = sc.read_match(args.match), sc.read_events(args.match)
    joints = pose.load_joints(args.match)
    if args.windows == "clip":
        windows = [("clip", CLIP)]
    else:
        shots = ev[(ev.event_type == "player_possession") & (ev.end_type == "shot")]
        windows = [(f"shot at {int(f)}", Window(args.match, int(f) - BEFORE, int(f) + AFTER))
                   for f in shots.frame_end if not CLIP.f0 - AFTER <= f <= CLIP.f1 + BEFORE]
    av = kit.dress(avatar.Avatar.build())
    for name, w in windows:
        try:
            d = inputs(match, ev, joints, w)
        except Exception as error:  # noqa: BLE001
            print(f"{name}: not built ({type(error).__name__}: {str(error)[:80]})", flush=True)
            continue
        for variant in args.variants:
            label, values = variant.split("=")
            kept = {}
            for pair in filter(None, values.split(";")):       # CONSTANT:value, of trackviz.avatar
                key, value = pair.split(":")
                kept[key] = getattr(avatar, key)
                setattr(avatar, key, (lambda joints, player: np.ones(len(joints)))
                        if key == "rigid" else type(kept[key])(float(value)))
            measure(av, d, f"{name} [{label}]", args.episodes)
            for key, value in kept.items():
                setattr(avatar, key, value)


if __name__ == "__main__":
    main()
