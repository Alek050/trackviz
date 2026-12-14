"""The MHR avatar's two measured choices (trackviz.avatar): how close the fit comes to the
provider's joints, and how many pose-corrective components the viewer needs (trackviz.viewer.data,
CORRECTIVES).

The fit runs on two sets of pose rows as the pose file has them, not moved onto the tracking: the
viewer's goal clip of 1996435 (joints.parquet, written by extract_pose.py) and 1925299's pose
frames 1000 to 1200 with a body. For each, every keypoint's distance to the provider's own joint,
unsmoothed, after the fit's calibrating second pass: median and 95th percentile.

Then the exact correctives of the clip's fitted bodies, compressed by `avatar.compress` to K
components, the basis in float16 and each body's coefficients in int8, against the exact ones, on
the clip (the basis's own bodies) and on 1925299 (out of sample, its codes on the clip's basis):
median, p95, p99, p99.9 and largest error a vertex, in millimetres, with the basis's size.

Needs the `avatars` extra and the pose data. python docs/research/checks/mhr_body.py
"""
import pathlib

import numpy as np
import pandas as pd
import torch

from trackviz import avatar, pose

VIEWER = pathlib.Path(__file__).resolve().parents[2] / "prototypes" / "viewer3d"
KS = (8, 16, 24, 32, 48, 64)


def rows(match: int | None):
    """The pose rows with a body: the clip's, or 1925299's pose frames 1000 to 1200."""
    if match is None:
        j = pd.read_parquet(VIEWER / "joints.parquet")
        return j[j.nose_x.notna()]
    j = pose.load_joints(match)
    j = j[j.nose_x.notna()]
    return j[j.pose_frame_id.isin(np.sort(j.pose_frame_id.unique())[1000:1200])]


def spread(mm: np.ndarray) -> str:
    return " / ".join(f"{np.percentile(mm, q):.2f}" for q in (50, 95, 99, 99.9)) + \
        f" / {mm.max():.1f}"


av = avatar.Avatar.build()
motions = {}
for name, match in (("the clip", None), ("1925299", 1925299)):
    j = rows(match)
    body = np.stack([j[[f"{n}_{a}" for a in "xyz"]].to_numpy(float) for n in pose.JOINTS], 1)
    err = j[[f"{n}_err" for n in pose.JOINTS]].to_numpy(float) / 100
    motions[name], residual = av.fit(body, j.player_id.to_numpy(), j.pose_frame_id.to_numpy(), err)
    print(f"{name}: {len(j)} bodies; each keypoint to the provider's joint, median "
          f"{np.nanmedian(residual) * 100:.2f} cm, "
          f"p95 {np.nanpercentile(residual, 95) * 100:.2f} cm", flush=True)

exact = {name: av.correctives(m) for name, m in motions.items()}
print("exact correctives on the clip, mm (median / p95 / p99 / p99.9 / max): "
      + spread(exact["the clip"].norm(dim=-1).cpu().numpy().ravel() * 1000))
for k in KS:
    basis, codes, scale = avatar.compress(exact["the clip"], k)
    b = torch.as_tensor(basis.astype(np.float32), device=av.device)
    errors = []
    for name, off in exact.items():
        if name != "the clip":
            codes, scale = avatar.encode(off, basis)
        coef = torch.as_tensor(codes * scale, device=av.device)
        errors.append(torch.cat([(torch.einsum("bk,kvn->bvn", coef[i:i + 512], b) - off[i:i + 512])
                                 .norm(dim=-1).flatten().cpu() for i in range(0, len(off), 512)])
                      .numpy() * 1000)
    print(f"K={k:3d}: the clip {spread(errors[0])}; 1925299 {spread(errors[1])} mm; basis "
          f"{basis.nbytes / 1e6:.2f} MB in float16", flush=True)
