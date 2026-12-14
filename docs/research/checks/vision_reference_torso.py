"""The occluder's torso in the reference vision code, against the paper and against this package.

The paper (Bekkers 2026, section 3.1.2) and its README say a player seen side-on hides less than one
seen chest-on. This measures the apparent width `_apparent_width_vec` gives an occluder 10 m away,
facing the observer and turned side-on, and then at the three cells per metre the reference's own
video renderer uses; trackviz.vision gives the same two cases for comparison, once with the
reference's 1.8 by 0.9 m torso, so that only the orientation differs, and once with its own
default, the paper's 0.5 by 0.3 m.

Run with a clone of github.com/USSoccerFederation/ssac26_visual_exploratory_behavior (commit
9c4b37c) and the package installed:
    python docs/research/checks/vision_reference_torso.py /path/to/that/clone
"""
import sys

import numpy as np

# the reference repository, from the path given
sys.path.insert(0, sys.argv[1])
from src.vision import Vision as Reference  # noqa: E402

from trackviz.vision import Vision  # noqa: E402

CASES = (("chest-on, facing the observer", np.pi), ("side-on", np.pi / 2))

for label, facing in CASES:
    ref = Reference(x=0.0, y=34.0, head_angle=0.0, speed=1.0, pitch_length=105, pitch_width=68)
    w = ref._apparent_width_vec(np.array([10.0]), np.array([34.0]), np.array([facing]))[0]
    print(f"reference, 1 cell/m   {label:30s} {np.degrees(w):6.2f} deg")
for label, facing in CASES:
    ref = Reference(x=0.0, y=34.0, head_angle=0.0, speed=1.0, pitch_length=105, pitch_width=68,
                    smoothing_multiplier=3)
    w = ref._apparent_width_vec(np.array([10.0]), np.array([34.0]), np.array([facing]))[0]
    print(f"reference, 3 cells/m  {label:30s} {np.degrees(w):6.2f} deg")
for torso, size in (("the reference's torso", {"human_width_m": 1.8, "human_depth_m": 0.9}),
                    ("the paper's torso", {})):
    for label, facing in CASES:
        ours = Vision(x=0.0, y=0.0, head_angle=0.0, speed=1.0, pitch=(105.0, 68.0), **size)
        w = ours._apparent_width(np.array([10.0]), np.array([0.0]), np.array([facing]))[0]
        print(f"trackviz, {torso:21s} {label:30s} {np.degrees(w):6.2f} deg")
