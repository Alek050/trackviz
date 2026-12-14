"""The clip page's picture: its shadow, contact shade and turf relief, each against its threshold.

Each line printed is one check with its threshold and PASS or FAIL. The shadow is read off the
page's own state, on frames spread over the clip in each of the four cameras and at both levels:
its map's texel on the turf against the turf one pixel covers across the view at the ball. The
other two are read off two stills of one frame that differ in one piece, with the film grain off:
the contact shade under a planted boot and away from every boot, with the bodies left out so the
turf shows; and the turf's relief on a square metre of plain turf from 3 m and from the broadcast
camera's place.

The page runs on a virtual clock, so a still is the same however long a frame takes. Chromium
renders on the CPU by default (SwiftShader), which needs no graphics card; `--window` opens it on
the NVIDIA card in a window on the desktop instead, as check_frames.py does, with the machine
free. Run after build_match.py --clip.

    python docs/prototypes/viewer3d/check_picture.py [--window] [PAGE]
"""
import argparse
import io
import os
from pathlib import Path

import numpy as np
import PIL.Image
from playwright.sync_api import Page, sync_playwright

from trackviz import style

HERE = Path(__file__).resolve().parent
SIZE = (1920, 1080)
CPU = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
GPU = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
CLOCK = """(() => {
  let now = 0; const queue = [];
  window.requestAnimationFrame = (cb) => { queue.push(cb); return queue.length; };
  window.cancelAnimationFrame = () => {};
  performance.now = () => now;
  window.__clock = { step(ms) { now += ms; for (const cb of queue.splice(0)) cb(now); } };
})();"""
HIDE = ".panel, .bar, #card, .head, .mark, #tags { visibility: hidden !important; }"
CAMERAS = ("broadcast", "tactical", "behind", "line")
# The thresholds, each written before its piece was built.
TEXEL = {"high": 1.0, "light": 2.0}
NEAR_M, FAR_M, CONTACT, STRAY = 0.05, 0.40, 0.15, 0.01
CLOSE_M, RELIEF_NEAR, RELIEF_FAR, RELIEF_DE = 3.0, 3.0, 1.5, 2.0
# A boot is read as a capsule round its two joints, set by eye on the avatar's boots; the patch of
# plain turf lies clear of every line and inside one mowing band on any pitch.
HEEL_M, TOE_M, SOLE_M = 0.08, 0.06, 0.05
PATCH, CONTACT_S = (-23.6, 17.0), 3.72
BROADCAST_M = (32.0, 19.0, 21.0)       # the broadcast camera: back, up, and half what it frames


def still(page: Page, picture: dict, steps: int = 6) -> np.ndarray:
    """(H, W, 3) the page's picture in linear light, after `picture` is set and `steps` frames."""
    page.evaluate(f"replay.picture({picture})")
    for _ in range(steps):
        page.evaluate("__clock.step(20)")
    png = PIL.Image.open(io.BytesIO(page.screenshot(timeout=240000))).convert("RGB")
    return style.decode(np.asarray(png, float).reshape(-1, 3) / 255).reshape(*png.size[::-1], 3)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def at(page: Page, image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The picture's values at pitch `points` (n, 3), and which of them fall inside it."""
    px = np.rint(np.array(page.evaluate("(p) => p.map((q) => replay.project(q))",
                                        points.tolist()))).astype(int)
    inside = (px[:, 0] >= 0) & (px[:, 0] < image.shape[1]) & (px[:, 1] >= 0) & (px[:, 1]
                                                                             < image.shape[0])
    px = np.clip(px, 0, [image.shape[1] - 1, image.shape[0] - 1])
    return image[px[:, 1], px[:, 0]], inside


def verdict(ok: bool, text: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {text}")
    return bool(ok)


def shadow(page: Page, duration: float) -> list[bool]:
    """The shadow map's texel against a pixel's turf, per level, over the clip in each camera."""
    out = []
    for level, most in TEXEL.items():
        page.evaluate(f"replay.pickLevel('{level}')")
        worst = {}
        for cam in CAMERAS:
            reads = [page.evaluate(f"replay.setCam('{cam}'); replay.t = {t}; replay.snap(); "
                                   "replay.shadow()") for t in np.linspace(0.2, duration - 0.2, 19)]
            worst[cam] = max(reads, key=lambda r: r["texel"] / r["pixel"])
        ratio = {c: r["texel"] / r["pixel"] for c, r in worst.items()}
        out.append(verdict(max(ratio.values()) <= most,
                           f"{level}: the shadow map's texel is at most "
                           + ", ".join(f"{ratio[c]:.2f} of a pixel's turf from the {c} camera "
                                       f"({worst[c]['texel'] * 100:.2f} against "
                                       f"{worst[c]['pixel'] * 100:.2f} cm)" for c in CAMERAS)
                           + f"; a {worst['broadcast']['map']} px map (up to {most:g})"))
    page.evaluate("replay.pickLevel('high')")
    return out


def contact(page: Page) -> bool:
    """The contact shade: the turf by a planted boot with it and without it, and far from all."""
    page.evaluate(f"replay.setCam('broadcast'); replay.t = {CONTACT_S}; replay.snap(); "
                  "replay.shadow()")
    feet = np.array(page.evaluate("replay.feet()")).reshape(-1, 2, 3)     # (boots, joint, xyz)
    boot = feet[feet[..., 2].sum(1).argmin()]
    x, y = boot[:, :2].mean(0)
    page.evaluate(f"replay.view([{x}, {y - 0.01}, 5], [{x}, {y}, 0], 30); replay.snap();")
    off = {"bodies": 0, "grain": 0, "relief": 0}
    without, shaded = still(page, off | {"contact": 0}), still(page, off | {"contact": 1})
    grid = np.stack(np.meshgrid(np.arange(-0.9, 0.9, 0.005) + x, np.arange(-0.9, 0.9, 0.005) + y),
                    -1).reshape(-1, 2)
    way = feet[:, 1, :2] - feet[:, 0, :2]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    a, b = feet[:, 0, :2] - HEEL_M * way, feet[:, 1, :2] + TOE_M * way
    along = np.clip(((grid[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
    gap = np.linalg.norm(grid[:, None] - a - along[..., None] * (b - a), axis=-1) - SOLE_M
    mine = gap[:, feet[..., 2].sum(1).argmin()]
    points = np.c_[grid, np.zeros(len(grid))]
    (dark, inside), (plain, _) = at(page, shaded, points), at(page, without, points)
    change = 1 - luma(dark) / luma(plain)
    by, away = inside & (mine > 0) & (mine <= NEAR_M), inside & (gap.min(1) > FAR_M)
    return verdict(change[by].mean() >= CONTACT and np.abs(change[away]).max() <= STRAY,
                   f"the contact shade darkens the turf within {NEAR_M * 100:.0f} cm of a planted "
                   f"boot by {change[by].mean():.0%} ({CONTACT:.0%} or more), and by "
                   f"{np.abs(change[away]).max():.1%} at most over {FAR_M * 100:.0f} cm from every "
                   f"boot ({STRAY:.0%} at most); {by.sum()} and {away.sum()} points on the turf "
                   f"at {CONTACT_S} s")


def relief(page: Page, pitch: list[float]) -> bool:
    """The turf's relief on a square metre of plain turf, from CLOSE_M and from the stand."""
    cx, cy = PATCH
    off = {"bodies": 0, "grain": 0, "contact": 0}
    grid = np.stack(np.meshgrid(np.arange(-0.5, 0.5, 0.01) + cx, np.arange(-0.5, 0.5, 0.01) + cy),
                    -1).reshape(-1, 2)
    points = np.c_[grid, np.zeros(len(grid))]
    back, up, half = BROADCAST_M
    stand = np.array([0.0, -(pitch[1] / 2 + back), up])
    reach = np.linalg.norm(stand - [cx, cy, 0.6])
    fov = np.degrees(2 * np.arctan(half / reach * SIZE[1] / SIZE[0]))
    views = {"close": f"replay.view([{cx}, {cy - 2.6}, 1.5], [{cx}, {cy}, 0], 30)",
             "stand": f"replay.view({stand.tolist()}, [{cx}, {cy}, 0.6], {fov})"}
    read = {}
    for name, view in views.items():
        page.evaluate(f"{view}; replay.snap();")
        flat, rough = still(page, off | {"relief": 0}), still(page, off | {"relief": 1})
        (a, inside), (b, _) = at(page, flat, points), at(page, rough, points)
        px = np.unique(np.rint(np.array(page.evaluate(
            "(p) => p.map((q) => replay.project(q))", points[inside].tolist()))).astype(int),
            axis=0)
        contrast = [luma(img[px[:, 1], px[:, 0]]).std() / luma(img[px[:, 1], px[:, 0]]).mean()
                    for img in (flat, rough)]
        colour = style.ciede2000(*(style.lab_rgb(style.encode(v[inside].mean(0)))[0]
                                   for v in (a, b)))
        read[name] = (contrast[1] / contrast[0], contrast, float(colour), len(px))
    close, stand_ = read["close"], read["stand"]
    return verdict(close[0] >= RELIEF_NEAR and stand_[0] <= RELIEF_FAR and stand_[2] <= RELIEF_DE,
                   f"the turf's relief: a square metre's contrast from {CLOSE_M:g} m is "
                   f"{close[0]:.1f} times the flat turf's ({close[1][1]:.3f} against "
                   f"{close[1][0]:.3f}, {RELIEF_NEAR:g} times or more), and from the broadcast "
                   f"camera {stand_[0]:.2f} times ({stand_[1][1]:.4f} against {stand_[1][0]:.4f}, "
                   f"{RELIEF_FAR:g} at most) with its mean colour {stand_[2]:.2f} of CIEDE2000 "
                   f"away ({RELIEF_DE:g} at most); {close[3]} and {stand_[3]} pixels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", nargs="?", default=str(HERE / "klimala_goal.html"))
    parser.add_argument("--window", action="store_true", help="on the NVIDIA card, in a window")
    args = parser.parse_args()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = (p.chromium.launch(headless=False, args=GPU, env={**os.environ, **D3D12})
                   if args.window else p.chromium.launch(args=CPU))
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]},
                                device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.add_init_script(CLOCK)
        page.goto(Path(args.page).resolve().as_uri() + "?level=high", timeout=240000)
        page.wait_for_function("window.replay !== undefined", timeout=240000, polling=200)
        page.add_style_tag(content=HIDE)
        page.evaluate("replay.setPlaying(false)")
        pitch = page.evaluate("replay.D.match.pitch")
        duration = page.evaluate("replay.D.windows[0].dur")
        passed = shadow(page, duration) + [contact(page), relief(page, pitch)]
        gpu = page.evaluate("(() => { const gl = replay.vision.renderer.getContext(), x = "
                            "gl.getExtension('WEBGL_debug_renderer_info'); return x ? "
                            "gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : gl.getParameter("
                            "gl.RENDERER); })()")
        browser.close()
    print(f"{sum(passed)} of {len(passed)} checks pass, on {gpu}")
    print("\n".join(errors) or "no page errors")


if __name__ == "__main__":
    main()
