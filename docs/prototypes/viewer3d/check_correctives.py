"""The page's pose correctives against their sum in float64, read back from the GPU.

The page sums MHR's 64 correctives once per pose frame for all 22 bodies into a float target, and
each vertex blends the two pose frames it is between (page.html, correctivesAt). Opened headless
on one frame, both targets are read back whole, and the vertex shader's own read is drawn for every
page vertex of one body, a point a pixel, at a blend of 0.37. Both are checked against the basis in
data.json times the window's codes and their scale, summed in numpy. Run after build_match.py
--clip; `python check_correctives.py 3.3` picks the second.
"""
import base64
import gzip
import json
import pathlib
import sys

import numpy as np
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
SLOT, U = 5, 0.37
PROBE = """async ([slot, u]) => {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.186.1/build/three.module.js");
  const { glsl, blend, sums, held, rows, codes, scale } = replay.correctives;
  const renderer = replay.vision.renderer;
  const W = sums[0].width, H = sums[0].height, K = scale.length, N = 22;
  const read = (target, w, h) => {
    const px = new Float32Array(w * h * 4), b = new Uint8Array(px.buffer);
    renderer.readRenderTargetPixels(target, 0, 0, w, h, px);
    let s = "";
    for (let i = 0; i < b.length; i += 0x8000) {
      s += String.fromCharCode(...b.subarray(i, i + 0x8000));
    }
    return btoa(s);
  };
  const poseOf = (texture) => held[sums.findIndex((s) => s.texture === texture)];
  const pose = [poseOf(blend.uSums0.value), poseOf(blend.uSums1.value)];
  const geo = replay.players[slot].mesh.geometry, count = geo.attributes.position.count;
  const h = Math.ceil(count / W), points = new THREE.BufferGeometry();
  points.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  points.setAttribute("mhrVertex", geo.attributes.mhrVertex);
  const material = new THREE.ShaderMaterial({ uniforms: { ...blend, uSlot: { value: slot } },
    vertexShader: glsl + `varying vec3 vC; void main() { vC = corrective();
      vec2 at = vec2(gl_VertexID % ${W}, gl_VertexID / ${W}) + 0.5;
      gl_Position = vec4(at / vec2(${W}.0, ${h}.0) * 2.0 - 1.0, 0.0, 1.0); gl_PointSize = 1.0; }`,
    fragmentShader: "varying vec3 vC; void main() { gl_FragColor = vec4(vC, 1.0); }" });
  const dots = new THREE.Points(points, material);
  dots.frustumCulled = false;
  const target = new THREE.WebGLRenderTarget(W, h, { type: THREE.FloatType, depthBuffer: false,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const mix = blend.uSumsMix.value;
  blend.uSumsMix.value = u;
  renderer.setRenderTarget(target);
  renderer.render(new THREE.Scene().add(dots), new THREE.Camera());
  renderer.setRenderTarget(null);
  blend.uSumsMix.value = mix;
  return { pose, rows, width: W, count, scale: Array.from(scale),
    codes: pose.map((f) => Array.from(codes.subarray(f * N * K, (f + 1) * N * K))),
    sums: pose.map((f) => read(sums[held.indexOf(f)], W, H)), vertex: read(target, W, h) };
}"""


def texels(b64: str) -> np.ndarray:
    """A float target read back as base64, its RGB per texel."""
    return np.frombuffer(base64.b64decode(b64), np.float32).reshape(-1, 4)[:, :3]


def main() -> None:
    when = float(sys.argv[1]) if len(sys.argv) > 1 else 3.3
    avatar = json.loads((HERE / "data.json").read_text())["avatar"]
    k, v = avatar["components"], avatar["vertices"]
    raw = gzip.decompress(base64.b64decode(avatar["basis"]))
    basis = np.frombuffer(raw, np.float16).astype(np.float64).reshape(k, v, 3)
    wide = np.uint16 if avatar["count"] < 65536 else np.uint32
    source = np.frombuffer(base64.b64decode(avatar["source"]), wide)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                          "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto((HERE / "klimala_goal.html").as_uri(), timeout=120000)
        page.wait_for_function("window.replay !== undefined", timeout=120000)
        page.evaluate(f"replay.setPlaying(false); replay.t = {when}; replay.snap();")
        page.wait_for_function(f"document.getElementById('time').textContent"
                               f".startsWith(({when}).toFixed(2) + ' ')", timeout=120000)
        out = page.evaluate(PROBE, [SLOT, U])
        browser.close()
    scale = np.array(out["scale"])
    exact = [np.einsum("nk,kvc->nvc", np.array(c, np.float64).reshape(22, k) * scale, basis)
             for c in out["codes"]]
    gpu = [texels(s).reshape(22, out["rows"] * out["width"], 3)[:, :v] for s in out["sums"]]
    summed = np.abs(np.stack(gpu) - np.stack(exact))
    blended = (1 - U) * exact[0][SLOT, source] + U * exact[1][SLOT, source]
    read = np.abs(texels(out["vertex"])[:out["count"]] - blended)
    top, p99 = np.abs(np.stack(exact)).max(), np.percentile(summed, 99)
    print(f"at {when} s, pose frames {out['pose']}: the GPU's sums of 22 bodies by {v} vertices "
          f"against float64, max {summed.max():.1e} m, p99 {p99:.1e}, the sums themselves up to "
          f"{top:.3f} m; the vertex shader's read of slot {SLOT}'s {len(source)} page vertices "
          f"at a blend of {U}, max {read.max():.1e} m")


if __name__ == "__main__":
    main()
