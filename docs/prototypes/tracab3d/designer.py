"""The kit designer: trackviz's viewer with one mannequin standing on the centre spot, and a panel
of named kits to paint on it live.

    .env/bin/python docs/prototypes/tracab3d/designer.py

writes the page (the editor, designer-ui.html, beside a one-second window of the mannequin
standing still), serves it on this computer only (127.0.0.1) and opens it in the browser. Every
change is saved at once to kits.json beside this script, the library viewer.py dresses each match
from: a club's home kit at home, its away kit away, Team A and Team B for a club with no kit of
its own. Ctrl+C stops it. Without kits.json the library starts from Team A, Team B and the
officials; --kits gives another file to edit (a library, or a kits file of sides to start one).
"""
from __future__ import annotations

import argparse
import base64
import http.server
import json
import os
import sys
import webbrowser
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


def library(path: Path) -> dict:
    """The library in `path`: as it is, or a kits file of sides as one (Team A at home, Team B
    away), or with no file the defaults, Team A, Team B and the officials."""
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if "kits" in raw:
        return raw
    sides = viewer.merged(KITS, raw)
    names = {"home": "Team A", "away": "Team B", "officials": "Officials"}
    return {"kits": {names[k]: sides[k] for k in names}, **names}


def check_library(lib: object) -> dict:
    """A library the page sends, before it replaces kits.json: named kits, each with a shirt."""
    if not (isinstance(lib, dict) and isinstance(lib.get("kits"), dict) and lib["kits"]
            and all(isinstance(k, dict) and isinstance(k.get("shirt"), dict)
                    for k in lib["kits"].values())):
        raise ValueError("not a library of kits")
    return lib


def serve(page: Path, store: Path, port: int) -> None:
    """The page and its library on 127.0.0.1: GET /kits.json reads the library, PUT /kits.json
    writes it (through a file of its own, so a stopped save leaves the last whole one)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if self.path in ("/", "/index.html"):
                self.send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/kits.json":
                self.send(200, json.dumps(library(store)).encode(), "application/json")
            else:
                self.send(404, b"", "text/plain")

        def do_PUT(self) -> None:  # noqa: N802
            if self.path != "/kits.json":
                return self.send(404, b"", "text/plain")
            try:
                size = int(self.headers["Content-Length"])
                lib = check_library(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, KeyError) as e:
                return self.send(400, str(e).encode(), "text/plain")
            lib.pop("_note", None)
            viewer.save_json(store, {"_note": "A library of kits for viewer.py, from the kit "
                                     "designer (designer.py).", **lib})
            self.send(200, b"saved", "text/plain")

        def log_message(self, *_: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"the kit designer is at {url}, saving to {store}; Ctrl+C stops it", file=sys.stderr)
    if not os.environ.get("TRACKVIZ_NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kits", type=Path, default=HERE / "kits.json",
                   help="the library to edit (default: kits.json beside this script)")
    p.add_argument("--port", type=int, default=8765, help="the port to serve on (0: any free one)")
    p.add_argument("--no-serve", action="store_true", help="only write the page")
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
    print(f"{args.out} written", file=sys.stderr)
    if not args.no_serve:
        serve(args.out, args.kits, args.port)


if __name__ == "__main__":
    main()
