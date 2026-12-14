"""Does the avatar's head point where the pose's head points?

For every fitted player-frame of the clip, the yaw of the avatar's gaze (the head bone turned from
rest, as the page reads it for the player's view and the vision layer) against the yaw from the ear
midpoint to the nose (`trackviz.orientation.head_yaw`), first on the raw joints and then on the
smoothed joints the fit sees, which splits the fit's error from the joints' own jitter. Run in the
trackviz environment with the `avatars` extra.
"""
import numpy as np
import torch

from extract_pose import CLIP
from trackviz import avatar, orientation, pose
from trackviz.io import skillcorner as sc
from trackviz.viewer.data import at_pose, bodies, tracking


def head_yaw(joints: np.ndarray) -> np.ndarray:
    nose, lear, rear = (joints[:, pose.JOINTS.index(j)] for j in ("nose", "lEar", "rEar"))
    return orientation.head_yaw(nose[:, 0], nose[:, 1], lear[:, 0], lear[:, 1], rear[:, 0],
                                rear[:, 1])


def main() -> None:
    match = sc.read_match(CLIP.match_id)
    _, _, order, xy, _ = tracking(match, CLIP)
    index = {p: i for i, p in enumerate(order)}
    joints = pose.load_joints(CLIP.match_id)
    joints = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                    & joints.pose_frame_id.between(CLIP.p0, CLIP.p0 + CLIP.p - 1)]
    k, n, body, err = bodies(joints, index, at_pose(xy, CLIP), CLIP)
    av = avatar.Avatar.build()
    fitted, _ = avatar.quantize(av.fit(body, n, k, err)[0])
    world = av.forward(fitted)
    head = av.names.index("c_head")
    # the body faces -y at rest (trackviz.avatar)
    gaze_at_rest = av.rest[head, :3, :3].T @ torch.tensor([0.0, -1.0, 0.0], device=av.device)
    gaze = (world[:, head, :3, :3] @ gaze_at_rest).cpu().numpy()
    yaw = np.arctan2(gaze[:, 1], gaze[:, 0])

    by_player = np.lexsort((k, n))
    smoothed = np.empty_like(body)
    smoothed[by_player] = avatar.smooth(body[by_player], k[by_player], n[by_player])
    for label, reference in (("raw joints", body), ("smoothed joints", smoothed)):
        seen = np.isfinite(head_yaw(reference))
        yaw_err = np.degrees(orientation.angular_error(yaw[seen], head_yaw(reference)[seen]))
        print(f"against the {label}, {seen.sum()} player-frames: "
              f"median {np.median(yaw_err):.1f}, p90 {np.percentile(yaw_err, 90):.1f}, "
              f"p99 {np.percentile(yaw_err, 99):.1f}, max {yaw_err.max():.1f} deg; "
              f"{(yaw_err > 45).sum()} over 45 deg")


if __name__ == "__main__":
    main()
