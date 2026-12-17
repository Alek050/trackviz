"""The layers the page works out again with players moved, read in the page itself against the
package's: the frame its ports read and what each port gives, after moving players through the
page's own move, on tracked frames of a page as built.

The page is opened headless on SwiftShader and taken to FRAMES tracked frames at seeded random of
up to WINDOWS of its windows; on each, players are moved in every way of check_ports.py's WAYS
(`check_ports.moves`). The page snaps a move to its tracked frame (`replay.moved.i`), and there:

  - the frame its ports read (`replay.moved.frame`) is set against `trackviz.viewer.moved.inputs`
    on the same frame with the same players moved, number by number, to the bit, which reads the
    window's transport, the float32 the page holds and the position it gives a moved player;
  - each port's outputs (`replay.moved.port`) against its layer run in Python on the moved frame,
    as check_ports.py compares them, with the layer's tolerance;
  - what the page then draws of each layer worked out again (`replay.moved.state`): a renderer per
    output its port gives, and no console error.

It fails on a frame that differs, an output past its tolerance, a layer the page does not draw,
and any console or page error.

    python docs/prototypes/viewer3d/check_ports_page.py PAGE [--frames N] [--windows N]
"""
from __future__ import annotations

import argparse
import base64
import functools
import http.server
import math
import sys
import threading
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from check_ports import WAYS, compare, moves, neutral
from trackviz import layers, whatif
from trackviz.io import skillcorner as sc
from trackviz.scene import Scene
from trackviz.viewer import moved, pack, ports
from trackviz.viewer.layers import built

FRAMES, WINDOWS = 6, 4
# the page's own passing options are the layer's port under the page's name for them
PAGE_NAME = {"passing_options": "options"}
READ = """async ([start, time, moves, names, target]) => {
  await replay.go(start); replay.moved.real(); replay.t = time;
  if (!replay.turf.active.includes(target)) replay.layer(target);
  for (const [n, x, y] of moves) replay.moved.to(n, x, y);
  return { i: replay.moved.i, frame: replay.moved.frame(), on: replay.turf.active.includes(target),
    ports: names.map((n) => replay.moved.port(n)), drawn: replay.moved.state(target) }; }"""


def same(a: object, b: object, where: str) -> list[str]:
    """Where two frames as JSON-like values differ, to the bit, NaN equal to NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{where}: keys {sorted(set(a) ^ set(b))} on one side alone"]
        return [d for k in a for d in same(a[k], b[k], f"{where}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{where}: {len(a)} items against {len(b)}"]
        return [d for k, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{where}[{k}]")]
    if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return [] if (math.isnan(a) and math.isnan(b)) or a == b else [f"{where}: {a!r} != {b!r}"]
    return [] if a == b else [f"{where}: {a!r} != {b!r}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=Path, help="a page the viewer built, its windows beside it "
                        "or inline")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    args = parser.parse_args()
    page = args.page.resolve()
    index, rng = pack.page_data(page), np.random.default_rng(13)
    scene = Scene.load(index["match"]["id"])
    names = sorted(n for n in ports.PORTED if layers.available()[n].recomputes)
    lays = dict(zip(names, built(names)))
    errors, found, frames_read, drawn = [], [], 0, {n: 0 for n in names}
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler,
                                            directory=str(page.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                          "--ignore-gpu-blocklist"])
        view = browser.new_page(viewport={"width": 640, "height": 360})
        view.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        view.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        view.goto(f"http://127.0.0.1:{server.server_port}/{page.name}?level=light", timeout=240000)
        view.wait_for_function("window.replay !== undefined", timeout=240000)
        view.evaluate("replay.setPlaying(false)")
        of = index["windows"]
        for w in (of[k] for k in sorted(rng.choice(len(of), min(args.windows, len(of)),
                                                    replace=False))):
            blob = (base64.b64decode(w["inline"]) if w["inline"]
                    else (page.parent / w["file"]).read_bytes())
            meta = pack.header(blob)["meta"]
            order = meta["players"]
            for i in sorted(rng.choice(meta["frames"], min(args.frames, meta["frames"]),
                                       replace=False)):
                base = scene.at(meta["f0"] + int(i))
                real = moved.inputs(base, order)
                for way in WAYS:
                    to = moves(way, rng, base)
                    ctx = whatif.move(base, to)
                    slot = {pid: k for k, pid in enumerate(order)}
                    # one layer on at a time of a kind of drawing: each frame draws the next
                    target = names[frames_read % len(names)]
                    got = view.evaluate(READ, [w["t0"], w["t0"] + int(i) / sc.FPS,
                                               [[slot[pid], *xy] for pid, xy in to.items()],
                                               [PAGE_NAME.get(n, n) for n in names],
                                               PAGE_NAME.get(target, target)])
                    where = f"window {meta['number']} frame {meta['f0'] + int(i)}, {way}"
                    frames_read += 1
                    if got["i"] != int(i):
                        found.append(f"{where}: the move landed on frame {got['i']}")
                        continue
                    found += same(real | {"xy": moved.positions(ctx, order)}, got["frame"],
                                  f"{where}: frame")[:5]
                    for n, port in zip(names, got["ports"]):
                        ref = neutral(layers.run(lays[n], ctx), order)
                        found += [f"{where}: {x}" for x in compare(n, ref, port or [],
                                                                   ports.tolerance(n))]
                        if n == target:
                            drawable = [o for o in ref if o["type"] != "PerFrame"]
                            drawn[n] += bool(got["drawn"])
                            if not got["on"] or (drawable and not got["drawn"]):
                                found.append(f"{where}: {n} is not drawn")
            print(f"window {meta['number']}: {args.frames} frames, {len(WAYS)} ways", flush=True)
        browser.close()
    server.shutdown()
    print("\n".join(f"  {n}: drawn on {drawn[n]} of {frames_read} moved frames" for n in names))
    print("\n".join(found[:40]))
    print("\n".join(errors[:20]) or "no console errors and no page errors")
    ok = frames_read > 0 and not found and not errors
    print(f"{'PASS' if ok else 'FAIL'}  {frames_read} moved frames, {len(names)} layers, "
          f"{len(found)} differences")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
