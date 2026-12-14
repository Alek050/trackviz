"""The page's vision shader against trackviz.vision.Vision.at, read back from its render target.

The page is opened headless with the vision layer on for one player at one moment; its shader is
rendered raw (the visibility, no colour or alpha) from above into a float target, and 3,000 pixels
on the pitch are read back with the inputs the page used: the observer's position, head and speed,
the height of the eyes and the head's pitch, and every other player's position and facing.
Vision.at evaluates the same points at height 0, so the field in elevation is in both. Then the
page's reading of a point with a height, the one it gives the ball, is set against Vision.at on
1,000 points up to 15 m in the air, half of them within 8 m of the observer, where the bounds in
elevation fall. A head that points under the horizon loses none of the turf, so both readings are
taken again with the head set 60 degrees over it, a case made up to bring the lower bound onto
the turf. Run after build_match.py --clip; `python check_vision.py Hollman 3.6` picks the player
and the second.
"""
import json
import sys

import numpy as np
from playwright.sync_api import sync_playwright

from extract_pose import HERE
from trackviz.vision import Vision

RAISED = np.deg2rad(60.0)   # a made-up head, high enough to put the lower bound on the turf
PROBE = """async (raised) => {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.186.1/build/three.module.js");
  const { material, plane, renderer, inputs } = replay.vision;
  if (raised !== null) { inputs.observer[5] = raised; material.uniforms.uEye.value.y = raised; }
  const [L, W] = replay.D.match.pitch, w = 1060, h = 736;
  const x0 = -L / 2 - 8, y0 = -W / 2 - 8, sx = (L + 16) / w, sy = (W + 16) / h;
  const scene = new THREE.Scene();
  scene.add(new THREE.Mesh(plane.geometry, material));
  const cam = new THREE.OrthographicCamera(x0, x0 + w * sx, y0 + h * sy, y0, 0.1, 100);
  cam.position.set(0, 0, 10); cam.lookAt(0, 0, 0);
  const target = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType });
  material.uniforms.uRaw.value = 1; material.transparent = false; material.needsUpdate = true;
  renderer.setRenderTarget(target); renderer.render(scene, cam); renderer.setRenderTarget(null);
  material.uniforms.uRaw.value = 0; material.transparent = true; material.needsUpdate = true;
  const px = new Float32Array(w * h * 4);
  renderer.readRenderTargetPixels(target, 0, 0, w, h, px);
  let seed = 7; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const samples = [];
  while (samples.length < 3000) {
    const i = Math.floor(rnd() * w), j = Math.floor(rnd() * h);
    const x = x0 + (i + 0.5) * sx, y = y0 + (j + 0.5) * sy;
    if (Math.abs(x) <= L / 2 && Math.abs(y) <= W / 2) samples.push([x, y, px[(j * w + i) * 4]]);
  }
  const [ox, oy] = inputs.observer, air = [];
  while (air.length < 1000) {
    const near = air.length % 2 === 0, r = 8 * rnd(), a = 2 * Math.PI * rnd();
    const x = near ? ox + r * Math.cos(a) : (rnd() - 0.5) * L;
    const y = near ? oy + r * Math.sin(a) : (rnd() - 0.5) * W, z = 15 * rnd();
    air.push([x, y, z, replay.vision.at(x, y, z).value]);
  }
  return { observer: inputs.observer, others: inputs.others, samples, air, pitch: [L, W] };
}"""


def main() -> None:
    who, when = (sys.argv[1], float(sys.argv[2])) if len(sys.argv) > 2 else ("Klimala", 6.6)
    data = json.loads((HERE / "data.json").read_text())
    slot = next(i for i, p in enumerate(data["players"]) if p["name"].endswith(who))
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                          "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto((HERE / "klimala_goal.html").as_uri(), timeout=120000)
        page.wait_for_function("window.replay !== undefined", timeout=120000)
        page.evaluate(f"replay.setPlaying(false); replay.select({slot}); replay.layer('vision');"
                      f" replay.t = {when}; replay.snap();")
        # a frame under the software renderer can outlast any fixed wait: wait for the one asked
        page.wait_for_function(f"document.getElementById('time').textContent"
                               f".startsWith(({when}).toFixed(2) + ' ')", timeout=120000)
        drawn, raised = page.evaluate(PROBE, None), page.evaluate(PROBE, float(RAISED))
        browser.close()
    read(f"{who} at {when} s", drawn)
    read("the same moment with the head set 60 deg over the horizon, a case made up to bring "
         "the lower bound onto the turf", raised)


def read(label: str, out: dict) -> None:
    """One probe of the page against Vision.at, printed."""
    ox, oy, head, speed, eye_z, pitch_up = out["observer"]
    others, s, a = np.array(out["others"]), np.array(out["samples"]), np.array(out["air"])
    v = Vision(ox, oy, head, speed, tuple(out["pitch"]), eye_z=eye_z, head_pitch=pitch_up)
    occluders = others[:, 0], others[:, 1], others[:, 2]
    plan = v.at(s[:, 0], s[:, 1], *occluders)
    turf = v.at(s[:, 0], s[:, 1], *occluders, z=np.zeros(len(s)))
    air = v.at(a[:, 0], a[:, 1], *occluders, z=a[:, 2])
    diff, up = np.abs(s[:, 2] - turf), np.abs(a[:, 3] - air)
    print(f"{label}, eyes {eye_z:.2f} m up and the head {np.degrees(pitch_up):+.1f} deg "
          f"from the horizon; {len(s)} pixels on the pitch, {int((turf > 0.01).sum())} of them "
          f"above 0.01 and {int(((plan > 0) & (turf == 0)).sum())} cut by the field in elevation: "
          f"shader against Vision.at, max {diff.max():.1e}, p99 {np.percentile(diff, 99):.1e}; "
          f"{len(a)} points up to 15 m in the air, {int((air > 0).sum())} of them in view and "
          f"{int(((v.at(a[:, 0], a[:, 1], *occluders) > 0) & (air == 0)).sum())} cut by the field "
          f"in elevation: the page's reading against Vision.at, max {up.max():.1e}")


if __name__ == "__main__":
    main()
