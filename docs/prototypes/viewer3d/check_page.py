"""The compiled page in Chromium: any console or page error; what the page does against its own
build, each line with PASS or FAIL (it opens at match speed, it draws the ball on the flights it
carries as trackviz.ball.Flight.at reads them, with every bounce on the turf, each shirt's name
sits over its number inside the back, and no text of the interface is under 12 px); and a
screenshot per camera and per layer at the moments that matter, with close-ups of the bodies and
the ball, into shots/.

Chromium renders on the CPU by default (SwiftShader), so a frame takes seconds and the waits allow
for it; `--window` opens it on the NVIDIA card in a window on the desktop instead, as
check_frames.py does, with the machine free. Run after build_match.py --clip;
`python check_page.py broadcast_goal close_ball` takes only those shots.
"""
import argparse
import base64
import json
import os

import numpy as np
from playwright.sync_api import Browser, Page, sync_playwright

from extract_pose import HERE
from trackviz.ball import Flight
from trackviz.offside import BALL_RADIUS_M
from trackviz.viewer import pack

OUT = HERE / "shots"
CPU = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
GPU = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
# The ball is read at INSTANTS times of the clip, none within OFF_FRAME of a pose frame, where a
# ball joined by lines between its samples would leave its flight; it has to sit within FLIGHT_M
# of the flight, and its underside within FLIGHT_M of the turf at a bounce. DRAWN_S are drawn and
# read off the ball itself. No text of the interface is under TEXT_PX, Muth's floor.
INSTANTS, OFF_FRAME, FLIGHT_M, TEXT_PX = 1200, 0.02, 0.001, 12
DRAWN_S = (1.01, 2.03, 3.07, 4.51, 6.89)
data = json.loads((HERE / "data.json").read_text())
fps = data["match"]["fps"]
goal = data["goals"][0]["frame"] / fps
first_pass = min(e["end"] for e in data["events"]
                 if e["type"] == "player_possession" and e["end_type"] == "pass") / fps
scorer = next(e["player"] for e in data["events"]
              if e["type"] == "player_possession" and e["end"] == data["goals"][0]["frame"])
keeper = next(i for i, p in enumerate(data["players"])
              if p["position"] == "GK" and p["side"] != data["players"][scorer]["side"])
# name: time, camera, layers
VIEWS = {"broadcast_pass": (first_pass, "broadcast", []), "broadcast_goal": (goal, "broadcast", []),
         "broadcast_options": (first_pass - 0.3, "broadcast", ["options"]),
         "tactical_runs": (5.0, "tactical", ["runs"]),
         "behind_press": (goal - 0.4, "behind", ["press"]),
         "line_offside": (first_pass, "line", ["offside"]),
         "broadcast_offside": (5.0, "broadcast", ["offside"]),
         "tactical_vision": (goal - 0.3, "tactical", ["vision"]), "eyes": (goal - 0.3, "eyes", [])}
# name: time, free camera placed from the scorer's head, the keeper's who conceded or the ball
# (offsets in metres)
CLOSE = {"close_front": (goal - 0.2, "head", (-3.2, -3.2, 2.0), 1.0),
         "close_back": (goal - 0.2, "head", (3.0, 2.6, 1.9), 1.1),
         "close_ball": (first_pass - 0.12, "ball", (-1.4, -1.9, 1.0), 0.3),
         "close_keeper": (goal - 0.2, "keeper", (3.0, -3.0, 1.6), 1.2)}
SMALL = """() => [...document.querySelectorAll('body *')]
  .filter((e) => !['SCRIPT', 'STYLE'].includes(e.tagName)
    && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()))
  .map((e) => [parseFloat(getComputedStyle(e).fontSize), e.className || e.tagName])
  .sort((a, b) => a[0] - b[0])[0]"""


def at(page: Page, t: float) -> None:
    """Jump to `t` and wait for a frame drawn there: the ball, the heads and the camera only move
    when a frame is drawn, and here one can take longer than any fixed wait."""
    page.evaluate(f"replay.t = {t}; replay.snap();")
    page.wait_for_function(f"document.getElementById('time').textContent"
                           f".startsWith(({t}).toFixed(2) + ' ')", timeout=120000)


def open_page(browser: Browser, **viewport: dict[str, int] | int) -> Page:
    page = browser.new_page(**viewport)
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
            if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    # the high level held: on the CPU the page's own frame times would step it down
    page.goto((HERE / "klimala_goal.html").as_uri() + "?level=high", timeout=120000)
    page.wait_for_function("window.replay !== undefined", timeout=120000)
    page.evaluate(f"replay.setPlaying(false); replay.select({scorer});")
    return page


def verdict(ok: bool, text: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {text}")


def ball_on_its_flights(page: Page) -> None:
    """The ball the page draws against `Flight.at` on the flights the page itself carries, the
    build's own (pack.decode): at INSTANTS times between pose frames, at every bounce, and on a
    few frames drawn, read off the ball as drawn."""
    window = pack.page_data(HERE / "klimala_goal.html")["windows"][0]
    meta, arrays, _, extra = pack.decode(base64.b64decode(window["inline"]))
    rate, samples = data["match"]["pose_fps"], arrays["ball"] / 1000
    t = np.sort(np.random.default_rng(0).uniform(0, window["dur"], 2 * INSTANTS))
    pf = t * rate - meta["offset"]
    between = (np.abs(pf - np.rint(pf)) > OFF_FRAME) & (pf <= len(samples) - 1)
    t, pf = t[between][:INSTANTS], pf[between][:INSTANTS]
    drawn = np.array(page.evaluate("(ts) => ts.map((t) => replay.ballAt(t))", t.tolist()))
    i = np.minimum(np.floor(pf).astype(int), len(samples) - 2)
    want = samples[i] + (pf - i)[:, None] * (samples[i + 1] - samples[i])   # no flight: the samples
    flown, low = np.zeros(len(t), bool), []
    for row in extra["flights"]:
        flight = Flight(*(np.array(row[k]) for k in ("t", "p", "v_in", "v_out")))
        on = (pf >= row["from"]) & (pf <= row["to"]) & ~flown
        want[on], flown[on] = flight.at((pf[on] - row["at"]) / rate), True
        hops = row["at"] + flight.t[flight.bounces] * rate
        hops = hops[(hops >= row["from"]) & (hops <= row["to"])]
        low += [page.evaluate(f"replay.ballAt({(h + meta['offset']) / rate})")[2] - BALL_RADIUS_M
                for h in hops]
    off, nodes = np.linalg.norm(drawn - want, axis=1), sum(len(r["t"]) for r in extra["flights"])
    verdict(len(t) >= 1000 and off.max() <= FLIGHT_M,
            f"the ball at {len(t)} instants between pose frames, {flown.sum()} of them on one of "
            f"the page's {len(extra['flights'])} flights ({nodes} nodes, "
            f"{len(json.dumps(extra['flights'], separators=(',', ':')))} bytes of the window): "
            f"the page's centre is at most {off.max() * 1000:.4f} mm from Flight.at (up "
            f"to {FLIGHT_M * 1000:g}), and from its samples joined by lines where no flight runs")
    verdict(len(low) > 0 and np.abs(low).max() <= FLIGHT_M,
            f"at its {len(low)} bounces the ball's underside is at most "
            f"{np.abs(low).max() * 1000:.4f} mm off the turf (up to {FLIGHT_M * 1000:g})")
    seen = []
    for when in DRAWN_S:
        at(page, when)
        seen.append(page.evaluate("[replay.ball.x - replay.ballAt(replay.t)[0], replay.ball.y - "
                                  "replay.ballAt(replay.t)[1], replay.ball.z - "
                                  "replay.ballAt(replay.t)[2]]"))
    verdict(np.abs(seen).max() < 1e-9,
            f"on {len(DRAWN_S)} frames drawn between pose frames the ball as drawn is the one "
            f"read above, to {np.abs(seen).max():.1e} m")


def names_on_the_shirts(page: Page) -> None:
    """Each shirt's name: its letters' height and its place over the number, and its width
    against the back's between the sleeves."""
    said = page.evaluate("replay.names()")
    room, (_, z, height), boxes = said["room"], said["number"], said["of"]
    widest = max(boxes, key=lambda b: len(b["name"]))
    over = min(b["box"][1] - b["box"][3] / 2 - (z + height / 2) for b in boxes)
    verdict(all(b["box"][2] <= room["width"] + 1e-9 for b in boxes) and over > 0,
            f"{len(boxes)} names over their numbers, letters {room['height'] * 100:g} cm high and "
            f"{room['gap'] * 100:g} cm over the number, each box starting {over * 100:.1f} cm or "
            f"more over it; none wider than the back's {room['width'] * 100:g} cm, "
            f"{sum(b['box'][2] >= room['width'] - 1e-9 for b in boxes)} of them set narrower to "
            f"fit; the longest, {widest['name']}, {widest['box'][2] * 100:.1f} cm")


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("shots", nargs="*", help="only these shots")
parser.add_argument("--window", action="store_true", help="on the NVIDIA card, in a window")
args = parser.parse_args()
errors: list[str] = []
wanted = set(args.shots)
OUT.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = (p.chromium.launch(headless=False, args=GPU, env={**os.environ, **D3D12})
               if args.window else p.chromium.launch(args=CPU))
    page = open_page(browser, viewport={"width": 1440, "height": 810})
    small = page.evaluate(SMALL)
    for name, (t, cam, layers) in VIEWS.items():
        if wanted and name not in wanted:
            continue
        on = f"for (const l of {json.dumps(layers)}) replay.layer(l);"
        page.evaluate(f"{on} replay.setCam('{cam}');")
        at(page, t)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / f"{name}.png"), timeout=180000)
        small = min(small, page.evaluate(SMALL), key=lambda s: s[0])
        page.evaluate(on)
        print(f"{name}: {page.inner_text('#clock')}, {cam}, {layers or 'no layer'}")
    if not wanted:
        speed = page.evaluate("[replay.speed, document.querySelector('[data-speed]"
                              "[aria-pressed=\"true\"]').dataset.speed]")
        verdict(speed == [1, "1"], f"the clip opens at {speed[0]:g}x, its {speed[1]}x button "
                "pressed (match speed is 1)")
        ball_on_its_flights(page)
        names_on_the_shirts(page)
        verdict(small[0] >= TEXT_PX, f"the smallest text of the interface is {small[0]:g} px, "
                f"on {small[1]!r} ({TEXT_PX} or more), over every view and layer shot")
    page.close()
    if not wanted or wanted & set(CLOSE):
        zoom = open_page(browser, viewport={"width": 960, "height": 640}, device_scale_factor=2)
        for name, (t, anchor, (dx, dy, dz), tz) in CLOSE.items():
            if wanted and name not in wanted:
                continue
            point = {"head": f"replay.players[{scorer}].head",
                     "keeper": f"replay.players[{keeper}].head", "ball": "replay.ball"}[anchor]
            at(zoom, t)
            zoom.evaluate(f"const a = {point}; replay.view([a.x + {dx}, a.y + {dy}, {dz}],"
                          f" [a.x, a.y, {tz}], 32);")
            zoom.wait_for_timeout(2000)
            zoom.screenshot(path=str(OUT / f"{name}.png"), timeout=180000)
            print(f"{name}: t {t:.2f} s")
    browser.close()
print("\n".join(errors) or "no console errors and no page errors")
