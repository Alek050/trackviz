"""The layers the clip's page draws by output type, read back off the page against what trackviz
gives on the same frame, and its filters, its Save frame and its search (trackviz.viewer).

On tracked frame SUGGEST, each line printed with PASS or FAIL and the difference it read: pitch
control's field rendered raw from above into a float target, 3,000 pixels on the pitch, against
its levels as packed and against the model's own values, read bilinearly as the page reads them;
each lane of the marking layer, its two ends, width and opacity against viz.per_pair's for the
model's pairs; every piece of every Marks layer of the window, the defensive lines among them,
against the layer's own marks, and half way to the next tracked frame held or carried as the
export says (`video.follows`); whom the layers are drawn for, one player with the lanes by either
end, by those he starts and by those that end on him, and the other team, each lane, ring, word,
path and mark of every layer drawn per player, per pair, as paths or as marks, and each of the
page's own passing options, presses and runs, against `who.keep` on what the page draws for every
player, the difference printed, and the legend's words against `who.words`; the panel, each layer
once under its theme by its name within reach of its scroll, with no line of the page's layer code
naming one; each layer's legend on three frames, which says there is nothing to show only
where the layer draws nothing; each event's card; each provider's filter,
the events it leaves against `trackviz.presets` and its credit; a frame saved with Save frame
opened as a PNG; and the search, each of its steps read off the page, the moved players where
`Suggestion.at` puts them, their bodies carried as far and ringed as not real, and every other
player where the tracking has him, with the real frame's layers off and the objective's field on;
and the searches that move one, two or three players alone, against the objective on that frame.

Chromium renders on the CPU by default (SwiftShader), so a frame takes seconds; `--window` opens it
on the NVIDIA card in a window on the desktop instead, as check_frames.py does, with the machine
free. Run after build_match.py --clip.

    python docs/prototypes/viewer3d/check_layers.py [--window]
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import PIL.Image
from playwright.sync_api import Page, sync_playwright

from extract_pose import F0, HERE, MID, SUGGEST
from trackviz import annealing, kitcolours, layers, presets, style, whatif
from trackviz.layers import Context, Marks, Paths, PerPair, PerPlayer
from trackviz.scene import Scene
from trackviz.viewer import PALETTE
from trackviz.viewer import layers as on_turf
from trackviz.viz import furniture, per_pair
from trackviz.viz import marks as viz_marks
from trackviz.viz import who as viz_who
from trackviz.viz.video import draws

CPU = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
GPU = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
FIELD, LANES = "pitch_control", "marking"
# the most of the picture the panel covers, so it can stay open over the play
PANEL_SHARE = 0.1
# a level as packed against the page's read of it, and a point the page carries in centimetres
LEVEL_TOL, CM = 1e-3, 0.0071
WRITTEN_M2 = 0.002           # what a millimetre on a moved player's place can change his value by
# a line of the page that draws, switches or reads its layers, where a layer's name would be a line
# of its own; elsewhere a name can be a word, as "possession" on an event's card
LAYER_CODE = re.compile(r"\b(?:turf|TURF|layers?|active|lead|outputs|RENDER|toggleLayer)\b")
# the two of the figures' words for whom a layer is drawn that the page says its own way
PAGE_WORDS = {viz_who.DRAWN_FOR: "Shown for", "No player": "No one"}
# the output types a choice of players reads, and the page's own layers it reads too
PICKED, OWN = ("PerPair", "PerPlayer", "Paths", "Marks"), ("options", "press", "runs")
RAW = """async (name) => {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.186.1/build/three.module.js");
  const { mesh } = replay.turf.state(name).find((s) => s && s.type === "Surface");
  const renderer = replay.vision.renderer, material = mesh.material;
  const [L, W] = replay.D.match.pitch, w = 1060, h = 736;
  const x0 = -L / 2 - 8, y0 = -W / 2 - 8, sx = (L + 16) / w, sy = (W + 16) / h;
  const scene = new THREE.Scene();
  scene.add(new THREE.Mesh(mesh.geometry, material));
  const cam = new THREE.OrthographicCamera(x0, x0 + w * sx, y0 + h * sy, y0, 0.1, 100);
  cam.position.set(0, 0, 10); cam.lookAt(0, 0, 0);
  const target = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType });
  material.uniforms.uRaw.value = 1; material.transparent = false; material.needsUpdate = true;
  renderer.setRenderTarget(target); renderer.render(scene, cam); renderer.setRenderTarget(null);
  material.uniforms.uRaw.value = 0; material.transparent = true; material.needsUpdate = true;
  const px = new Float32Array(w * h * 4);
  renderer.readRenderTargetPixels(target, 0, 0, w, h, px);
  let seed = 11; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const samples = [];
  while (samples.length < 3000) {
    const i = Math.floor(rnd() * w), j = Math.floor(rnd() * h);
    const x = x0 + (i + 0.5) * sx, y = y0 + (j + 0.5) * sy, o = (j * w + i) * 4;
    if (Math.abs(x) <= L / 2 && Math.abs(y) <= W / 2) samples.push([x, y, px[o], px[o + 1]]);
  }
  return samples;
}"""
FRAME = "new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))"


def verdict(ok: bool, text: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {text}", flush=True)
    return bool(ok)


def bilinear(levels: np.ndarray, grid: list, xy: np.ndarray) -> np.ndarray:
    """`levels` (ny, nx) at points `xy` (n, 2), as the page's field shader reads them: the four
    cells round a point by their bilinear weights, a cell with no value left out."""
    x0, dx, nx, y0, dy, ny = grid
    c = np.c_[(xy[:, 0] - x0) / dx, (xy[:, 1] - y0) / dy]
    i0, f = np.floor(c).astype(int), c - np.floor(c)
    total, weight = np.zeros(len(xy)), np.zeros(len(xy))
    for di in (0, 1):
        for dj in (0, 1):
            i, j = i0[:, 0] + di, i0[:, 1] + dj
            ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
            v = np.where(ok, levels[np.clip(j, 0, ny - 1), np.clip(i, 0, nx - 1)], np.nan)
            k = (f[:, 0] if di else 1 - f[:, 0]) * (f[:, 1] if dj else 1 - f[:, 1])
            ok &= np.isfinite(v) & (v <= on_turf.LEVELS)
            total += np.where(ok, k * np.nan_to_num(v), 0.0)
            weight += np.where(ok, k, 0.0)
    return total / np.maximum(weight, 1e-12)


def field(page: Page, scene: Scene, order: list, kits: dict) -> bool:
    """Pitch control as the page draws it against its packed levels and the model's values."""
    page.evaluate(f"replay.turf.on('{FIELD}')")
    page.evaluate(FRAME)
    s = np.array(page.evaluate(RAW, FIELD))
    (row,), arrays = on_turf.export([scene.at(SUGGEST)], [layers.get(FIELD)], order, kits)
    out = row["outputs"][0]
    grid = out["frames"][0]["grid"]
    packed = arrays[out["array"]].reshape(grid[5], grid[2]).astype(float)
    (model,) = layers.run(layers.get(FIELD), scene.at(SUGGEST))
    exact = np.clip(np.asarray(model.values, float), 0, 1) * on_turf.LEVELS
    page_level = s[:, 2] * on_turf.LEVELS
    against = np.abs(page_level - bilinear(packed, grid, s[:, :2])) / on_turf.LEVELS
    model_gap = np.abs(page_level - bilinear(exact, grid, s[:, :2])) / on_turf.LEVELS
    page.evaluate(f"replay.turf.on('{FIELD}')")
    return verdict(against.max() <= LEVEL_TOL and (s[:, 3] > 0.5).all(),
                   f"pitch control at frame {SUGGEST}: on {len(s)} pixels of the pitch the page's "
                   f"level is at most {against.max():.1e} of the scale from its packed levels "
                   f"(up to {LEVEL_TOL:g}) and {model_gap.max():.1e} from the model's own "
                   f"values, the packing's rounding to {on_turf.LEVELS} levels")


def lanes(page: Page, scene: Scene) -> bool:
    """Each lane of the marking layer against viz.per_pair's width and opacity for its pair, paired
    by both ends, since two defenders can mark one attacker: its start START_M out from the first
    player, or half way, and its end on the second."""
    page.evaluate(f"replay.turf.on('{LANES}')")
    page.evaluate(FRAME)
    # each lane drawn: [start x, y, end x, y, width at the end, opacity]
    drawn = np.array(page.evaluate(f"replay.turf.state('{LANES}')[0].lanes"))
    page.evaluate(f"replay.turf.on('{LANES}')")
    ctx = scene.at(SUGGEST)
    (pairs,) = layers.run(layers.get(LANES), ctx)
    at = ctx.players.set_index("player_id")[["x", "y"]]
    df = pairs.pairs[pairs.pairs["value"].notna()]
    a, b = at.loc[df["from_id"]].to_numpy(float), at.loc[df["to_id"]].to_numpy(float)
    length = np.linalg.norm(b - a, axis=1, keepdims=True)
    start = a + (b - a) / np.maximum(length, 1e-12) * np.minimum(per_pair.START_M, length / 2)
    width = per_pair.width(df["value"].to_numpy(float))
    strength = (np.nan_to_num(np.clip(df["strength"].to_numpy(float), 0, 1))
                if "strength" in df else 1.0)
    alpha = per_pair.ALPHA[0] + per_pair.ALPHA[1] * strength
    gap = np.maximum(np.linalg.norm(drawn[:, None, 0:2] - start[None], axis=-1),
                     np.linalg.norm(drawn[:, None, 2:4] - b[None], axis=-1))
    k = gap.argmin(1)
    one_each = len(set(k.tolist())) == len(k) == len(df)
    end = gap[np.arange(len(k)), k].max()
    w, o = np.abs(drawn[:, 4] - width[k]).max(), np.abs(drawn[:, 5] - alpha[k]).max()
    return verdict(one_each and end <= CM and w <= 1e-3 and o <= 1e-3,
                   f"marking at frame {SUGGEST}: {len(drawn)} lanes drawn for the model's "
                   f"{len(df)} pairs, one a pair, each end {end * 100:.2f} cm at most from where "
                   f"its pair puts it (up to {CM * 100:.2f}), its width {w:.1e} m and its "
                   f"opacity {o:.1e} from viz.per_pair's")


def pieces_of(out: Marks) -> list[tuple[str, np.ndarray]]:
    """The pieces the page draws for a Marks, each its mesh's kind and its points: a polygon its
    fill and its edge round the ring, a line its edge, a star its outline filled, a point its dot,
    a word none."""
    want = []
    for m in out.marks:
        xy = np.asarray(m.xy, float)[:, :2]
        if m.glyph == "star":
            want.append(("ShapeGeometry", furniture.star(xy[0], viz_marks.POINT_M / 2
                                                         * furniture.STAR_AREA)))
        elif m.kind == "polygon":
            want += [("ShapeGeometry", xy), ("BufferGeometry", np.r_[xy, xy[:1]])]
        elif m.kind == "line":
            want.append(("BufferGeometry", xy))
        elif m.kind == "point":
            want.append(("CircleGeometry", xy[:1]))
    return want


def drawn_points(piece: dict) -> np.ndarray:
    """A piece's points as the page drew it: a dot's centre, an edge's points down its middle (each
    segment a quad of two triangles), a fill's vertices."""
    if piece["shape"] == "CircleGeometry":
        return np.array([piece["at"]], float)
    v = np.array(piece["xy"], float).reshape(-1, 2)
    if piece["shape"] == "BufferGeometry":
        v = v.reshape(-1, 6, 2)
        return np.r_[(v[:, 0] + v[:, 5]) / 2, (v[-1:, 1] + v[-1:, 2]) / 2]
    return v


def apart(shape: str, a: np.ndarray, b: np.ndarray) -> float:
    """How far a drawn piece's points are from a mark's: point by point along an edge or at a dot,
    and both ways for a fill, whose vertices three.js may reverse and close."""
    if shape == "ShapeGeometry":
        d = np.linalg.norm(a[:, None] - b[None], axis=-1)
        return float(max(d.min(1).max(), d.min(0).max()))
    return float(np.linalg.norm(a - b, axis=1).max()) if len(a) == len(b) else np.inf


def marks(page: Page, scene: Scene) -> bool:
    """Every Marks layer of the window at the frame, each piece the page draws against the nearest
    of the layer's own of its kind, the defensive lines among them, which draw only under an
    organised defence (`trackviz.block.structure`)."""
    ctx = scene.at(SUGGEST)
    worst, counts, equal = 0.0, [], True
    for name in page.evaluate("replay.turf.rows.map((r) => r.name)"):
        outs = [o for o in layers.run(layers.get(name), ctx) if isinstance(o, Marks)]
        if not outs:
            continue
        page.evaluate(f"replay.turf.on('{name}')")
        page.evaluate(FRAME)
        states = page.evaluate(f"replay.turf.state('{name}')")
        page.evaluate(f"replay.turf.on('{name}')")
        drawn = [p for s in states if s and s["type"] == "Marks" for p in s["pieces"]]
        want = [p for o in outs for p in pieces_of(o)]
        left = list(range(len(want)))
        for piece in drawn:
            pts = drawn_points(piece)
            gaps = [(apart(piece["shape"], pts, want[k][1]), k) for k in left
                    if want[k][0] == piece["shape"]]
            gap, k = min(gaps, default=(np.inf, None))
            worst = max(worst, gap)
            if k is not None:
                left.remove(k)
        equal &= len(drawn) == len(want) and not left
        counts.append(f"{name} {len(drawn)} for {len(want)}")
    total = sum(int(c.split()[-1]) for c in counts)
    return verdict(equal and total > 0 and worst <= CM,
                   f"the Marks layers at frame {SUGGEST}, pieces drawn for the layer's: "
                   f"{', '.join(counts)}; each point {worst * 100:.2f} cm at most from its mark's "
                   f"(up to {CM * 100:.2f})")


def panel(page: Page) -> bool:
    """Every layer of the window and the page's own five once in the panel, under the theme and by
    the name PANEL gives each, all of them within its scroll, and the panel over PANEL_SHARE of
    the picture at most; and no line of the page's layer code names a layer of the window
    (LAYER_CODE); a name quoted elsewhere is printed with its line."""
    rows = page.evaluate("replay.turf.rows.map((r) => [r.name, r.group])")
    placed = page.evaluate("[...document.querySelectorAll('[data-layer]')].map((b) => "
                           "[b.dataset.layer, b.parentElement.dataset.theme, b.innerText.trim()])")
    want = {(n, s.theme, s.label) for n, s in on_turf.PANEL.items()
            if n in on_turf.NATIVE.values() or n in dict(rows)}
    # each button scrolled to in turn, and the share of the picture the panel covers
    hidden, share = page.evaluate("""() => {
      const box = (e) => e.getBoundingClientRect(), p = box(document.getElementById("panel"));
      const foot = Math.min(p.bottom, box(document.querySelector(".bar")).top);
      const layers = [...document.querySelectorAll("[data-layer]")];
      const out = layers.filter((b) => {
        b.scrollIntoView({ block: "center" });
        const r = box(b);
        return !r.height || r.bottom > foot || r.top < p.top || r.right > p.right;
      });
      layers[0].scrollIntoView({ block: "end" });
      return [out.length, p.width * p.height / (innerWidth * innerHeight)];
    }""")
    lines = (HERE.parents[2] / "src" / "trackviz" / "viewer" / "page.html").read_text().splitlines()
    named, words = [], []
    for n, _ in rows:
        for k, line in enumerate(lines, 1):
            if f'"{n}"' in line or f"'{n}'" in line:
                (named if LAYER_CODE.search(line) else words).append(f"{n} on line {k}")
    return verdict({tuple(p) for p in placed} == want and len(placed) == len(want) and not hidden
                   and share <= PANEL_SHARE and not named,
                   f"{len(placed)} layers in the panel, the window's {len(rows)} and the page's "
                   f"own, each once under its theme by its name, {hidden} of them out of reach of "
                   f"its scroll; the panel over {share:.0%} of the picture at 1440 by 810 (up to "
                   f"{PANEL_SHARE:.0%}); named in page.html's layer code: "
                   f"{', '.join(named) or 'none'}"
                   + (f"; quoted as a word elsewhere: {', '.join(words)}" if words else ""))


def legends(page: Page) -> bool:
    """Every layer switched on alone on three frames of the window: its legend holds its name, its
    line and its source, says there is nothing to show exactly where the layer draws nothing
    (`viz.video.draws` on the layer's own outputs), and no title that says so anywhere; and a
    layer that puts another off says which."""
    said = {p["name"]: p for p in page.evaluate("replay.D.panel")}
    rows = {r["name"]: r for r in page.evaluate(
        "replay.turf.rows.map((r) => ({ name: r.name, credit: r.credit }))")}
    scene, count = Scene.load(MID), page.evaluate("replay.D.windows[0].frames")
    wrong, read, empty = [], 0, "Nothing to show right now."
    for i in (5, SUGGEST - F0, count - 10):
        at(page, i / 10)
        ctx = scene.at(F0 + i)
        for name in rows:
            page.evaluate(f"replay.turf.on('{name}')")
            page.evaluate(FRAME)
            text = page.evaluate("document.getElementById('legend').innerText")
            page.evaluate(f"replay.turf.on('{name}')")
            (lay,) = on_turf.built([name])
            shows = draws(layers.run(lay, ctx))
            source = said[name]["source"] or rows[name]["credit"]
            read += 1
            if not (said[name]["label"] in text and said[name]["line"] in text and source in text
                    and (empty not in text) == shows and "\nNo " not in text):
                wrong.append(f"{name} at {F0 + i}")
    page.evaluate("replay.turf.on('block'); replay.turf.on('offside')")
    page.evaluate(FRAME)
    swap = f"Replaces {said['block']['label']}." in page.evaluate(
        "document.getElementById('legend').innerText")
    page.evaluate("replay.turf.on('offside')")
    at(page, (SUGGEST - F0) / 10)
    return verdict(not wrong and swap,
                   f"the legend of each of the window's {len(rows)} layers alone on 3 frames, "
                   f"{read} read: its name, its line and its source, and nothing to show only "
                   f"where the layer draws nothing; off: {', '.join(wrong) or 'none'}; a layer "
                   f"that puts another off {'says' if swap else 'does not say'} which")


def cards(page: Page) -> bool:
    """Every event of the window's card, as the pointer shows it and whole: a title, six rows at
    most under the pointer, no value missing or written as the data's own word, and no row that
    only says no."""
    short, full = page.evaluate("[replay.cards(false), replay.cards(true)]")
    rows = [len(re.findall("<dt>", c["html"])) for c in short]
    bad = [c["html"] for c in full
           if re.search(r"undefined|null|NaN|\w_\w|<dd>(no|false|)</dd>", c["html"])]
    kinds = ", ".join(f"{n} {k}" for k, n in Counter(c["type"] for c in short).items())
    return verdict(bool(short) and max(rows) <= 6 and not bad,
                   f"{len(short)} events' cards ({kinds}): {min(rows)} to {max(rows)} rows under "
                   f"the pointer (6 at most); with a value missing or in the data's own words, "
                   f"{len(bad)}")


def at(page: Page, t: float) -> None:
    """Jump to `t` and wait for a frame drawn there: the clock may already read `t`, so a frame
    after it too, which draws a layer just switched on."""
    page.evaluate(f"replay.t = {t}; replay.snap();")
    page.wait_for_function(f"document.getElementById('time').textContent.startsWith("
                           f"({t}).toFixed(2) + ' ')", timeout=120000)
    page.evaluate(FRAME)


def between(page: Page) -> bool:
    """Half way from tracked frame SUGGEST to the next, every Marks layer of the window as its
    export says (`video.follows`): held as on SUGGEST where its marks are not the same marks on the
    next frame, else each edge's and dot's point half way between the two frames'."""
    i, t = SUGGEST - F0, (SUGGEST - F0) / 10
    rows = page.evaluate(f"replay.turf.rows.map((r) => [r.name, r.outputs.map((o) => "
                         f"o.type === 'Marks' ? o.carry[{i}] : null)])")
    held, carried, worst = [], [], 0.0
    for name, carry in rows:
        if all(c is None for c in carry):
            continue
        page.evaluate(f"replay.turf.on('{name}')")
        seen = []
        for when in (t, t + 0.05, t + 0.1):
            at(page, when)
            seen.append(page.evaluate(f"replay.turf.state('{name}')"))
        page.evaluate(f"replay.turf.on('{name}')")
        for j, c in enumerate(carry):
            if c is None:
                continue
            now, mid, nxt = (s[j]["pieces"] for s in seen)
            (carried if c else held).append(name)
            if len(mid) != len(now) or (c and len(mid) != len(nxt)):
                worst = np.inf
                continue
            for k, piece in enumerate(mid):
                if piece["shape"] == "ShapeGeometry" and c:
                    continue                     # a fill's vertices, which three.js may reorder
                want = drawn_points(now[k])
                if c:
                    want = (want + drawn_points(nxt[k])) / 2
                worst = max(worst, float(np.abs(drawn_points(piece) - want).max()))
    at(page, t)
    return verdict(bool(held or carried) and worst <= CM,
                   f"half way to the next tracked frame, the Marks layers held: "
                   f"{', '.join(held) or 'none'}; carried: {', '.join(carried) or 'none'}; each "
                   f"point {worst * 100:.2f} cm at most from where the export puts it (up to "
                   f"{CM * 100:.2f})")


def named(outs: list, slot: dict) -> Counter:
    """What the page names of a layer's outputs on a frame, as the export packs them
    (`trackviz.viewer.layers`): each lane by its two slots, each ring and each word by its slot (a
    boolean's ring where it holds, a number's ring, any other value's word), each path by its
    slot, each mark by its team."""
    c: Counter = Counter()
    for o in outs:
        if isinstance(o, PerPair):
            df = o.pairs[o.pairs["from_id"].isin(slot) & o.pairs["to_id"].isin(slot)]
            c.update(("lane", slot[int(a)], slot[int(b)])
                     for a, b in zip(df["from_id"], df["to_id"]))
        elif isinstance(o, PerPlayer):
            v = o.values[o.values.index.isin(slot) & o.values.notna()]
            if pd.api.types.is_bool_dtype(v.dtype):
                v = v[v.to_numpy(bool)]
            kind = "ring" if pd.api.types.is_numeric_dtype(v.dtype) else "word"
            c.update((kind, slot[int(p)]) for p in v.index)
        elif isinstance(o, Paths):
            c.update(("path", slot[int(p)])
                     for p in o.points["player_id"].unique() if int(p) in slot)
        elif isinstance(o, Marks):
            c.update(("mark", m.team) for m in o.marks)
    return c


def seen(states: list) -> Counter:
    """The same names read off a layer's renderers on the page (`replay.turf.state`)."""
    c: Counter = Counter()
    for s in filter(None, states):
        if s["type"] == "PerPair":
            c.update(("lane", a, b) for a, b in s["pairs"])
        elif s["type"] == "PerPlayer":
            c.update([("ring", n) for n in s["rings"]] + [("word", n) for n in s["words"]])
        elif s["type"] == "Paths":
            c.update(("path", n) for n in s["slots"])
        elif s["type"] == "Marks":
            c.update(("mark", t) for t in s["teams"])
    return c


def own(drawn: dict) -> Counter:
    """The page's own layers as drawn (`replay.who.native`): each passing option and each press by
    its two slots, each run by its runner's."""
    return Counter([(k, a, b) for k in ("options", "press") for a, b in drawn[k]]
                   + [("runs", n) for n in drawn["runs"]])


def own_kept(names: Counter, order: list, ctx: Context, who: viz_who.Who, ends: str) -> Counter:
    """`who.keep` on the page's own layers as drawn for every player (`own`): the passing options
    and the presses as lanes from the passer and the presser, the runs as paths by their runner."""
    slot, c, drawn = {int(p): n for n, p in enumerate(order)}, Counter(), list(names.elements())
    for k in ("options", "press"):
        ends_of = [x[1:] for x in drawn if x[0] == k]
        pairs = pd.DataFrame({"from_id": [order[a] for a, _ in ends_of],
                              "to_id": [order[b] for _, b in ends_of], "value": 0.5})
        kept = viz_who.keep(PerPair(pairs=pairs), ctx, who, ends).pairs
        c.update((k, slot[int(a)], slot[int(b)]) for a, b in zip(kept["from_id"], kept["to_id"]))
    runs = Paths(points=pd.DataFrame({"player_id": [order[x[1]] for x in drawn if x[0] == "runs"],
                                      "frame_id": SUGGEST, "x": 0.0, "y": 0.0}))
    c.update(("runs", slot[int(p)])
             for p in viz_who.keep(runs, ctx, who, ends).points["player_id"])
    return c


def chosen(page: Page, scene: Scene, order: list) -> list[bool]:
    """Whom the layers are drawn for (trackviz.viz.who) on tracked frame SUGGEST, each layer of
    the window drawn per player, per pair, as paths or as marks, and each of the page's own
    passing options, presses and runs, one at a time, since one on switches off the rest of its
    group: the player the most of them name, with the lanes by either end, by those he starts and
    by those that end on him, and the other team. What the page draws with each choice against
    `who.keep` on what it draws for every player, layer by layer, the difference printed, with the
    page's own counted against what they draw for every player; and the legend's words against
    `who.words`."""
    ctx, slot = scene.at(SUGGEST), {int(p): n for n, p in enumerate(order)}
    rows = page.evaluate(f"replay.turf.rows.filter((r) => r.outputs.some((o) => "
                         f"{list(PICKED)}.includes(o.type))).map((r) => r.name)")
    outs = {n: layers.run(layers.get(n), ctx) for n in rows}
    whole = {n: layers.get(n).whole for n in rows}

    def drawn(name: str, who: viz_who.Who, ends: str) -> tuple[Counter, list, str]:
        js = sorted(who) if isinstance(who, set) else who
        page.evaluate(f"replay.who.set({json.dumps(js)}, '{ends}')")
        page.evaluate(FRAME)
        names = (own(page.evaluate("replay.who.native")) if name in OWN
                 else seen(page.evaluate(f"replay.turf.state('{name}')")))
        return (names, page.evaluate("replay.who.words"),
                page.evaluate("document.getElementById('legend').textContent"))

    def each(cases: list) -> dict:
        """Each layer switched on alone and read under each (who, ends) of `cases`."""
        out = {}
        for name in [*rows, *OWN]:
            page.evaluate(f"replay.turf.on('{name}')")
            out[name] = [drawn(name, who, ends) for who, ends in cases]
            page.evaluate(f"replay.turf.on('{name}')")
        page.evaluate("replay.who.set(true, 'both')")
        return out

    every = {name: read[0][0] for name, read in each([(True, "both")]).items()}
    count: Counter = Counter()
    for c in every.values():
        for name, k in c.items():
            count.update({v: k for v in name[1:] if isinstance(v, int)})
    n = min(count, key=lambda s: (-count[s], s))
    pid, side = order[n], ctx.players.set_index("player_id").loc[order[n], "team"]
    other = "away" if side == "home" else "home"
    cases = [({pid}, "both"), ({pid}, "from"), ({pid}, "to"), (other, "both")]
    said = [f"slot {n}, player {pid}", f"slot {n}, player {pid}, the lanes he starts",
            f"slot {n}, player {pid}, the lanes that end on him", f"the {other} team"]
    reads, total, found = each(cases), sum(sum(c.values()) for c in every.values()), []
    for j, (who, ends) in enumerate(cases):
        gaps, kept_n, told = [], 0, True
        lines = [PAGE_WORDS.get(w, w) for w, _ in viz_who.words(scene.match, who, ends)]
        for name in [*rows, *OWN]:
            got, words, legend = reads[name][j]
            if name in OWN:
                want = own_kept(every[name], order, ctx, who, ends)
            else:
                kept = outs[name] if whole[name] else [viz_who.keep(o, ctx, who, ends)
                                                       for o in outs[name]]
                want = every[name] & named(kept, slot)
            kept_n += sum(got.values())
            told &= words == lines and PAGE_WORDS[viz_who.DRAWN_FOR] in legend and all(
                w in legend for w in lines)
            if got != want:
                gaps.append(f"{name} {sum((got - want).values())} more and "
                            f"{sum((want - got).values())} fewer")
        mine = ", ".join(f"{k} {sum(reads[k][j][0].values())} of {sum(every[k].values())}"
                         for k in OWN)
        found.append(verdict(not gaps and told and 0 < kept_n < total,
                             f"drawn for {said[j]} at frame {SUGGEST}: {kept_n} of the {total} "
                             f"lanes, rings, words, paths and marks drawn for every player in "
                             f"{len(rows)} layers and the page's own ({mine}), as who.keep leaves "
                             f"them; off: {'; '.join(gaps) or 'none'}; the legend "
                             f"{'says' if told else 'does not say'} {' / '.join(lines)}"))
    return found


def filters(page: Page, scene: Scene) -> bool:
    """Each provider's filter the page offers (`trackviz.presets`): of its type, the window's
    events left are those it selects over the whole match as the 2D figure reads them, every other
    event kept, its credit in the legend, and every event back with none."""
    every = page.evaluate("replay.events.map((e) => [e.id, e.type])")
    offered = page.evaluate("replay.D.presets.map((p) => [p.name, p.type, p.credit])")
    said, ok = [], True
    for name, kind, credit in offered:
        chosen = set(map(str, presets.PRESETS[name].select(scene.events)))
        want = [e for e in every if e[1] != kind or e[0] in chosen]
        page.evaluate(f"replay.preset('{name}')")
        page.evaluate(FRAME)
        left = page.evaluate("replay.events.map((e) => [e.id, e.type])")
        legend = page.evaluate("document.getElementById('legend').textContent")
        kept = sum(e[1] == kind for e in left)
        ok &= left == want and kept > 0 and credit in legend
        said.append(f"{name} keeps {kept} of the window's {sum(e[1] == kind for e in every)} "
                    f"{kind}")
    page.evaluate("replay.preset('')")
    page.evaluate(FRAME)
    back = page.evaluate("replay.events.map((e) => [e.id, e.type])") == every
    return verdict(ok and back and bool(said),
                   f"the provider's filters: {'; '.join(said) or 'none'}, the other events kept "
                   f"and each credited in the legend; with none, "
                   f"{'every' if back else 'not every'} event back")


def saved(page: Page) -> bool:
    """Save frame from a page opened from disk, outside the artifacts' viewer: the browser's own
    download, opened as a PNG."""
    with page.expect_download(timeout=120000) as d:
        page.click("#save-btn")
    path = HERE / "shots" / d.value.suggested_filename
    path.parent.mkdir(exist_ok=True)
    d.value.save_as(path)
    img = PIL.Image.open(path)
    size = page.evaluate("[replay.vision.renderer.domElement.width, "
                         "replay.vision.renderer.domElement.height]")
    return verdict(img.format == "PNG" and list(img.size) == size,
                   f"Save frame: {path.name}, a {img.format} of {img.size[0]} by {img.size[1]} "
                   f"pixels, the canvas's size")


def search(page: Page, scene: Scene, order: list) -> list[bool]:
    """Each step of the page's search as drawn against `Suggestion.at`, the players' spots and
    their bodies as drawn, each body's root carried as far as its player is moved from the
    tracking, every moved player ringed as not real; and what the search leaves on."""
    s = annealing.suggest(scene.at(SUGGEST), "danger")
    # the real frame's pitch control on, to see it go off in the search
    page.evaluate(f"replay.turf.on('{FIELD}'); replay.whatif.step(0)")
    data = page.evaluate("replay.whatif.data")
    tracked = scene.at(SUGGEST).players.set_index("player_id")[["x", "y"]]
    worst, still, body, unringed, base = 0.0, 0.0, 0.0, 0, None
    steps = list(range(len(data["steps"])))
    for j in steps:
        page.evaluate(f"replay.whatif.step({j})")
        page.evaluate(FRAME)
        xy = np.array(page.evaluate("replay.whatif.xy"))
        roots = np.array(page.evaluate("replay.whatif.roots"))
        rings = page.evaluate("replay.whatif.rings")
        # step 0 moves nobody: the bodies as on the real frame
        base = roots if base is None else base
        k = data["steps"][j]["k"]
        at = (s.at(k) if k else s.start).players.set_index("player_id")[["x", "y"]]
        moved = {int(p) for p in (s.at(k).moved if k else ())}
        for n, pid in enumerate(order):
            target, real = at.loc[pid].to_numpy(float), tracked.loc[pid].to_numpy(float)
            body = max(body, float(np.hypot(*(roots[n] - base[n] - (target - real)))))
            if pid in moved:
                worst = max(worst, float(np.hypot(*(xy[n] - target))))
                unringed += not rings[n]
            else:
                still = max(still, float(np.hypot(*(xy[n] - real))))
    off = page.evaluate(f"!replay.turf.state('{FIELD}')[0].mesh.visible")
    own = page.evaluate("replay.whatif.state(replay.whatif.data.layers[0].name)[0].mesh.visible")
    page.evaluate(f"replay.whatif.exit(); replay.turf.on('{FIELD}')")
    return [verdict(worst <= CM and still <= CM,
                    f"the search on frame {SUGGEST}: over its {len(steps)} steps each moved player "
                    f"stands {worst * 100:.2f} cm at most from where Suggestion.at puts him and "
                    f"every other {still * 100:.2f} cm from the tracking (up to {CM * 100:.2f})"),
            verdict(body <= CM and not unringed,
                    f"the bodies as drawn in the search: each root carried {body * 100:.2f} cm at "
                    f"most off how far Suggestion.at moves its player (up to {CM * 100:.2f}), "
                    f"and {unringed} moved player-steps without their ring as not real"),
            verdict(off and own, f"in the search the real frame's pitch control is "
                                 f"{'off' if off else 'on'} and the objective's field "
                                 f"{'on' if own else 'off'}")]


def some_alone(page: Page, scene: Scene, order: list) -> bool:
    """The searches that move one, two or three players alone (`trackviz.annealing.apart`): for
    every set the page offers, its value after the move against the objective's own on the frame
    with those players where the set puts them, each within the limit, no set worse than one
    inside it and the best of each size first; and for the best of each size and eight more at
    seeded random, the players as drawn, those moved where the set puts them and every other where
    the tracking has him."""
    ctx = scene.at(SUGGEST)
    goal, was = annealing.OBJECTIVES["danger"](ctx), ctx.players.set_index("player_id")
    page.evaluate("replay.whatif.step(0)")
    data = page.evaluate("replay.whatif.data")
    sets, value, off, far = data["sets"], {}, 0, 0.0
    for s in sets:
        to = {order[n]: (x, y) for n, x, y in s["moved"]}
        value[tuple(sorted(s["who"]))] = v = goal.value(whatif.move(ctx, to) if to else ctx)
        (_, ((_, before), (_, now))), = s["notes"]
        # the places travel to the millimetre, which can carry a value over a rounding's edge
        off += before != goal.written(goal.value(ctx)) or now not in {
            goal.written(v + edge) for edge in (-WRITTEN_M2, 0, WRITTEN_M2)}
        for p, (x, y) in to.items():
            far = max(far, abs(x - was.at[p, "x"]), abs(y - was.at[p, "y"]))
    worse = sum(any(value[q] < v - 0.005 for q in value if set(q) < set(p))
                for p, v in value.items())
    best = [next(s for s in sets if len(s["who"]) == k) for k in (1, 2, 3)]
    first = all(value[tuple(sorted(b["who"]))] <= min(
        v for p, v in value.items() if len(p) == len(b["who"])) + 0.005 for b in best)
    gap = 0.0
    picks = np.random.default_rng(5).choice(len(sets), 8, replace=False)
    for s in [*best, *(sets[i] for i in picks)]:
        page.evaluate(f"replay.whatif.move({json.dumps(s['who'])})")
        page.evaluate(FRAME)
        xy = np.array(page.evaluate("replay.whatif.xy"))
        want = was.loc[order, ["x", "y"]].to_numpy(float)
        for n, x, y in s["moved"]:
            want[n] = x, y
        gap = max(gap, float(np.hypot(*(xy - want).T).max()))
    page.evaluate("replay.whatif.exit()")
    sizes = Counter(len(s["who"]) for s in sets)
    return verdict(not off and not worse and first and gap <= CM
                   and far <= annealing.LIMIT_M + 1e-3,
                   f"moving some of the defence alone on frame {SUGGEST}: "
                   f"{', '.join(f'{n} sets of {k}' for k, n in sorted(sizes.items()))}; {off} "
                   f"whose words are not the objective's on that frame, {worse} worse than a set "
                   f"inside them, the best of each size {'' if first else 'not '}first; nobody "
                   f"moved over {far:.2f} m along an axis (up to {annealing.LIMIT_M:g}); on "
                   f"{len(best) + len(picks)} of them drawn, each player {gap * 100:.2f} cm at "
                   f"most from where he should stand (up to {CM * 100:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", action="store_true", help="on the NVIDIA card, in a window")
    args = parser.parse_args()
    scene = Scene.load(MID)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = (p.chromium.launch(headless=False, args=GPU, env={**os.environ, **D3D12})
                   if args.window else p.chromium.launch(args=CPU))
        page = browser.new_page(viewport={"width": 1440, "height": 810}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto((HERE / "klimala_goal.html").as_uri() + "?level=high", timeout=240000)
        page.wait_for_function("window.replay !== undefined", timeout=240000)
        page.evaluate(f"replay.setPlaying(false); replay.t = {(SUGGEST - F0) / 10}; replay.snap();")
        page.wait_for_function(f"document.getElementById('time').textContent.startsWith("
                               f"({(SUGGEST - F0) / 10}).toFixed(2) + ' ')", timeout=120000)
        ids = page.evaluate("replay.D.windows[0].players")
        order = [int(i) for i in ids]
        kits = kitcolours.match_kits(scene.match.sheet, style.avoid(PALETTE))
        passed = [panel(page), legends(page), cards(page), field(page, scene, order, kits),
                  lanes(page, scene), marks(page, scene), between(page),
                  *chosen(page, scene, order),
                  filters(page, scene), saved(page), *search(page, scene, order),
                  some_alone(page, scene, order)]
        gpu = page.evaluate("(() => { const gl = replay.vision.renderer.getContext(), x = "
                            "gl.getExtension('WEBGL_debug_renderer_info'); return x ? "
                            "gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : gl.getParameter("
                            "gl.RENDERER); })()")
        browser.close()
    print(f"{sum(passed)} of {len(passed)} checks pass, on {gpu}")
    print("\n".join(errors) or "no page errors")


if __name__ == "__main__":
    main()
