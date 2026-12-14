"""The clip's page as mp4, one per camera, at match speed: the page's own playback stepped on a
virtual clock, 50 frames a second, each frame a screenshot of the page on the NVIDIA card (a
headed Chromium, as check_frames.py opens it), then encoded with ffmpeg. The clock makes every
frame take the same 20 ms of the page's time however long the screenshot takes, so the camera's
easing and the motion are the page's own. Run after build_match.py --clip, with the machine free
and the GPU idle: a window opens on the desktop and crawls frame by frame while it captures, and
the frames of each camera stay in OUT_DIR beside its mp4.

    python docs/prototypes/viewer3d/render_video.py OUT_DIR [broadcast tactical top]
"""
import os
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
FPS, SECONDS, SIZE = 50, 7.6, (1920, 1080)      # the clip's 190 intervals of 1/25 s
ARGS = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
CLOCK = """(() => {
  let now = 0; const queue = [];
  window.requestAnimationFrame = (cb) => { queue.push(cb); return queue.length; };
  window.cancelAnimationFrame = () => {};
  performance.now = () => now;
  window.__clock = { step(ms) { now += ms; for (const cb of queue.splice(0)) cb(now); } };
})();"""
HIDE = ".panel, .bar, #card { visibility: hidden !important; }"
# the top camera stands over the middle of where the clip's ball goes (x -51.6 to -21.4, y -0.6
# to 26.6, read off the clip's arrays), a hair south of it so the far touchline is up
CAMERAS = {
    "broadcast": "replay.setCam('broadcast');",
    "tactical": "replay.setCam('tactical');",
    "top": "replay.view([-36, 12.5, 56], [-36, 13, 0], 30);",
}
GPU = ("(() => { const gl = replay.vision.renderer.getContext(), x = gl.getExtension("
       "'WEBGL_debug_renderer_info'); return x ? gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : "
       "gl.getParameter(gl.RENDERER); })()")


def record(browser, name: str) -> None:
    frames = OUT / name
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.png"):                 # ffmpeg encodes every frame it finds there
        old.unlink()
    page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script(CLOCK)
    page.goto((HERE / "klimala_goal.html").as_uri() + "?level=high", timeout=240000)
    page.wait_for_function("window.replay !== undefined", timeout=240000, polling=200)
    page.add_style_tag(content=HIDE)
    page.evaluate("replay.setPlaying(false); document.querySelector('[data-speed=\"1\"]').click();"
                  f"{CAMERAS[name]} replay.t = 0; replay.snap();")
    for _ in range(10):                                  # paused: shaders, textures, shadow map
        page.evaluate(f"__clock.step({1000 / FPS})")
    page.wait_for_timeout(1500)
    page.evaluate("replay.t = 0; replay.snap(); replay.setPlaying(true);")
    n = round(SECONDS * FPS) - 1                     # the step that ends the clip starts it over
    for i in range(n):
        page.evaluate(f"__clock.step({1000 / FPS})")
        page.screenshot(path=str(frames / f"{i:04d}.png"), timeout=120000)
    print(f"{name}: {n} frames on {page.evaluate(GPU)}; the page's time at the end "
          f"{page.evaluate('replay.t'):.2f} s; errors {errors or 'none'}", flush=True)
    page.close()
    out = OUT / f"klimala_goal_{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    str(frames / "%04d.png"), "-c:v", "libx264", "-crf", "16", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out}: {out.stat().st_size / 2 ** 20:.1f} MB", flush=True)


with sync_playwright() as p:
    browser = p.chromium.launch(headless=False, args=ARGS, env={**os.environ, **D3D12})
    for name in sys.argv[2:] or list(CAMERAS):
        record(browser, name)
    browser.close()
