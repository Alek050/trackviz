"""The whole match's page in headless Chromium, served over HTTP as the artifact serves it: any
console or page error, the window each instant opens, and a screenshot of each into shots/match/.

The instants: twelve in each half at seeded random, each goal two seconds before and after, and
the first and last frame of eight windows at seeded random; the page goes to each with
`replay.go`, which opens that window first. Run after build_match.py. Chromium renders on the CPU
here (SwiftShader), so a frame takes seconds; the waits allow for it.
"""
import functools
import http.server
import json
import threading
import time

import numpy as np
from playwright.sync_api import sync_playwright

from extract_pose import HERE

OUT = HERE / "shots" / "match"
MARK = '<script id="replay-data" type="application/json">'


def index() -> dict:
    """The page's inline index, read back from match.html."""
    html = (HERE / "match.html").read_text()
    start = html.index(MARK) + len(MARK)
    return json.loads(html[start:html.index("</script>", start)])


def instants(d: dict) -> list[tuple[str, float]]:
    rng = np.random.default_rng(7)
    out = [(f"half{p['period']}", float(t)) for p in d["periods"]
           for t in np.sort(rng.uniform(p["t0"], p["t1"], 12))]
    for m in d["marks"]:
        if m["kind"] == "goal":
            out += [("goal_before", m["t"] - 2), ("goal_after", m["t"] + 2)]
    for w in sorted(rng.choice(len(d["windows"]), 8, replace=False)):
        win = d["windows"][w]
        out += [("first", win["t0"]), ("last", win["t0"] + win["dur"] - 0.05)]
    return out


def window_of(d: dict, t: float) -> int:
    return max(i for i, w in enumerate(d["windows"]) if w["t0"] <= t)


def main() -> None:
    d = index()
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler,
                                            directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    OUT.mkdir(parents=True, exist_ok=True)
    errors, wrong, t0 = [], [], time.perf_counter()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                           "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(f"http://127.0.0.1:{server.server_port}/match.html", timeout=180000)
        page.wait_for_function("window.replay !== undefined", timeout=180000)
        page.evaluate("replay.setPlaying(false)")
        for n, (label, t) in enumerate(instants(d)):
            page.evaluate(f"replay.go({t})")
            # a frame drawn at that time: the bodies and the camera move only when one is drawn
            page.wait_for_function(f"Math.abs(replay.drawn - {t}) < 1e-6", timeout=120000)
            got, want = page.evaluate("replay.window"), window_of(d, t)
            if got != want:
                wrong.append((label, t, got, want))
            page.screenshot(path=str(OUT / f"{n:02d}_{label}_{t:.0f}s.png"))
            print(f"{label} at {t:.1f} s: window {got} (want {want})", flush=True)
        browser.close()
    server.shutdown()
    print(f"{len(instants(d))} instants in {time.perf_counter() - t0:.0f} s; "
          f"{len(wrong)} in the wrong window; "
          + ("no console errors and no page errors" if not errors else f"ERRORS: {errors[:5]}"))


if __name__ == "__main__":
    main()
