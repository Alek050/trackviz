"""How smoothly the compiled page plays, on the real GPU: the frame intervals of 6 s of playback.

Where the GPU is reached through Mesa's d3d12 driver, headless Chromium gets only SwiftShader or
llvmpipe; a headed one on an X11 display, with ANGLE over GL and that driver on the NVIDIA adapter,
renders on the card. Vsync and the frame-rate limit are off, so a frame takes what it costs: the
broadcast camera, playing at match speed from 2.0 s, 4 s to warm up, then each interval between
frames and the CPU time of the page's animation callbacks. A frame over 16.7 ms misses a 60 Hz
screen; one whose callback fills most of its interval was spent on the CPU, the rest on the GPU.
`--level` holds the page at one level of picture, since left to itself it steps down when frames
run slow; `--vsync` keeps the screen's vsync, as a viewer plays it, where a late frame is one that
skips a refresh; `--runs` repeats the reading, each run a page of its own. The line printed says
which card drew. Only the NVIDIA adapter is taken: a run through that driver on the integrated one
crashed the system, so the page on integrated graphics is read without it. A window opens on the
desktop while it runs: run it with the machine free and the GPU idle (nvidia-smi), since a timing
taken beside another job says nothing of the page. Run after build_match.py --clip;
`python check_frames.py PAGE ...` times other builds too.
"""
import argparse
import os
import pathlib

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
ARGS = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
UNCAPPED = ["--disable-gpu-vsync", "--disable-frame-rate-limit"]
# a frame is late past a 60 Hz refresh with no vsync, and past a refresh and a half with it, where
# every interval is a whole number of refreshes
LATE_MS = {False: 16.7, True: 25.0}
WRAP = """(() => {
  const raf = window.requestAnimationFrame.bind(window);
  window.__frames = new Map();
  window.requestAnimationFrame = (cb) => raf((t) => { const s = performance.now(); cb(t);
    __frames.set(t, (__frames.get(t) ?? 0) + performance.now() - s); }); })();"""
READ = """(late) => { const t = [...__frames.keys()], cpu = [...__frames.values()];
  const raw = t.slice(1).map((v, i) => v - t[i]), gap = raw.slice().sort((a, b) => a - b);
  const q = (p) => gap[Math.min(gap.length - 1, Math.floor(gap.length * p))];
  // the interval from frame i to frame i + 1 holds frame i's callback
  const missed = raw.map((g, i) => [g, cpu[i]]).filter(([g]) => g > late);
  const gl = replay.vision.renderer.getContext(), x = gl.getExtension('WEBGL_debug_renderer_info');
  return { frames: t.length, median: q(0.5), p90: q(0.9), p99: q(0.99), max: gap.at(-1),
    missed: missed.length, cpu: missed.filter(([g, c]) => c > g / 2).length,
    over100: raw.filter((g) => g > 100).length,
    gpu: x ? gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) }; }"""
START = ("document.querySelector('[data-speed=\"1\"]').click(); replay.setCam('broadcast'); "
         "replay.t = 2.0; replay.snap(); replay.setPlaying(true);")


def measure(browser, path: pathlib.Path, level: str | None, late: float) -> dict:
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page.add_init_script(WRAP)
    page.goto(path.resolve().as_uri() + (f"?level={level}" if level else ""), timeout=240000)
    page.wait_for_function("window.replay !== undefined", timeout=240000)
    page.evaluate(START)
    page.wait_for_timeout(4000)
    page.evaluate("__frames.clear()")
    page.wait_for_timeout(6000)
    out = page.evaluate(READ, late)
    page.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", type=pathlib.Path, default=[HERE / "klimala_goal.html"])
    parser.add_argument("--level", choices=("high", "light"), help="hold the page at this level")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--vsync", action="store_true", help="with the screen's vsync, as a "
                        "viewer plays it, in place of every frame at what it costs")
    args = parser.parse_args()
    late = LATE_MS[args.vsync]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=ARGS + ([] if args.vsync else UNCAPPED),
                                    env={**os.environ, **D3D12})
        for path in args.pages:
            for _ in range(args.runs):
                r = measure(browser, path, args.level, late)
                print(f"{path}{f' at {args.level}' if args.level else ''}"
                      f"{' with vsync' if args.vsync else ''}: {r['frames']} "
                      f"frames in 6 s on {r['gpu']}; interval median {r['median']:.1f} ms, p90 "
                      f"{r['p90']:.1f}, p99 {r['p99']:.1f}, max {r['max']:.0f}; {r['missed']} "
                      f"over {late:g} ms ({r['cpu']} of them mostly CPU), {r['over100']} over "
                      f"100 ms", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
