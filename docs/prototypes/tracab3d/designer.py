"""The kit designer: trackviz's viewer with one mannequin standing on the centre spot, and a panel
of named kits to paint on it live.

    .env/bin/python docs/prototypes/tracab3d/designer.py [--kits kits.json]
    open docs/prototypes/tracab3d/kit-designer.html

One file, no server: the editor (designer-ui.html) is written into the page, beside a one-second
window of the mannequin standing still. The page keeps its library of kits in the browser between
visits, and saves it as a kits file that viewer.py reads (--kits kits.json --home "Feyenoord -
Home" --away "FC Twente - Away"). --kits opens a library, or a kits file of sides, to start from.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import viewer  # noqa: E402
from build import KITS  # noqa: E402

from trackviz.io import tracab  # noqa: E402

FPS = 25
# the arms hang from the shoulders, a little out from the body and ahead of it
ARM_DOWN = {"left": np.array([0.22, -0.05, -1.0]), "right": np.array([-0.22, -0.05, -1.0])}


def standing(rig: viewer.Rig) -> np.ndarray:
    """TRACAB's 21 points of MHR at rest with the arms down, (21, 3) in PART_NAMES order."""
    p = viewer.rest_points(rig)
    for side, down in ARM_DOWN.items():
        shoulder = p[f"{side}_shoulder"]
        turn, _ = Rotation.align_vectors([down], [p[f"{side}_wrist"] - shoulder])
        for part in ("elbow", "wrist"):
            p[f"{side}_{part}"] = shoulder + turn.apply(p[f"{side}_{part}"] - shoulder)
    return np.array([p[name] for name in tracab.PART_NAMES], np.float32)


def library(path: Path | None) -> dict:
    """The kits to open with: a library as it is, or a kits file of sides as one named by side."""
    raw = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if "kits" in raw:
        return raw
    sides = viewer.merged(KITS, raw)
    names = {"home": "Home", "away": "Away", "officials": "Officials"}
    return {"kits": {names[k]: sides[k] for k in names}, **names}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kits", type=Path, help="a kits file or library to open with")
    p.add_argument("--template", type=Path, help="a page trackviz wrote, to take its avatar from")
    p.add_argument("--out", type=Path, default=HERE / "kit-designer.html")
    args = p.parse_args()

    tpl = viewer.template(args.template)
    rig = viewer.Rig(tpl["avatar"])
    ctx = {"rig": rig, "fps": FPS, "rest": viewer.rest_segments(rig),
           "net": viewer.corrective_net(tpl["avatar"]), "proportions": {}, "ids": {},
           "ground": {}, "clock0": lambda period, f0: 0.0}
    pose = standing(rig)
    s = tracab.Skeletons(frame=np.arange(FPS), team=np.array([1]), jersey=np.array([10]),
                         points=np.broadcast_to(pose, (FPS, 1, 21, 3)).copy(),
                         ball=np.tile(np.float32([30.0, 20.0, 0.11]), (FPS, 1)), fps=FPS)
    meta, blob = viewer.window(ctx, s, [(0, 1)], 0, 1, 0, slice(0, FPS), True)
    meta.update(t0=0.0, dur=(meta["end"] - meta["f0"]) / FPS, file=None,
                inline=base64.b64encode(blob).decode())

    kits = library(args.kits)
    home = viewer.merged(KITS["home"], kits["kits"].get(kits.get("home"), {}))
    sheet = {"home": viewer.kit(home, False), "away": viewer.kit(KITS["away"], False),
             "keepers": {"home": viewer.kit({**home, **home["keeper"]}, True),
                         "away": viewer.kit({**KITS["away"], **KITS["away"]["keeper"]}, True)},
             "officials": viewer.kit(KITS["officials"], False)}
    data = {"title": "Kit designer",
            "match": {"id": 0, "home": "Kit", "away": "Designer", "date": "2000-01-01",
                      "competition": "Kit designer", "pitch": [105.0, 68.0], "fps": FPS,
                      "pose_fps": FPS},
            "kits": sheet, **{k: tpl[k] for k in viewer.KEEP},
            "players": [{"id": 1, "side": "home", "number": 10, "name": "Name", "position": ""}],
            "windows": [meta], "periods": [{"period": 1, "t0": 0.0, "t1": meta["dur"]}],
            "bands": [], "score0": [0, 0], "marks": [], "panel": [], "presets": [],
            "kit_marks": {"home": sheet["home"]["shirt"], "away": sheet["away"]["shirt"]}}
    viewer.write_page(args.out, data)
    ui = (HERE / "designer-ui.html").read_text(encoding="utf-8")
    start = json.dumps(kits).replace("</", "<\\/")
    with args.out.open("a", encoding="utf-8") as f:
        f.write(f'\n<script type="application/json" id="kit-library">{start}</script>\n{ui}')
    print(f"{args.out}: open it in a browser", file=sys.stderr)


if __name__ == "__main__":
    main()
