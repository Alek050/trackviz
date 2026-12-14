"""The clip's page used as a coach uses it, with the mouse and the keyboard and none of the page's
own hooks but to read what is on it: each use case printed with PASS or FAIL and what it read.

The panel: its tabs, folded and opened, remembered on the next visit. The layers: each of them
switched on and off from its button and from its legend, three at once, one putting off another of
its kind, its line under the pointer. The players: one, several, a team and a half, from the list
and on the pitch, their names over them and the layers theirs alone, let go one by one and all at
once, with the lanes by either end. Whose view and whose vision it is. The what if: one, two, three
and all of the defence by number, by name and on the pitch, and back. The board: there and back, on
black, white or turf, the wheel and the pitch dragged, the layers on it. Players moved by hand: on
the board and in 3D,
one and several, from where the search left them, what follows them and what is not offered, and
back by the button and by playing on. The clips: a play found and played to its end with its layer
and its player, what was on given back, several kept with a note, played in a row and there on the
next visit, and SkillCorner's filters. The settings, the cards under the pointer and kept by a
press, the cameras with the free one dragged, the playback by button, key, bar and event, a frame
saved, and the page at four sizes of window with nothing over anything else.

Chromium renders on the CPU by default (SwiftShader), so a frame takes a good part of a second;
`--window` opens it on the NVIDIA card in a window on the desktop instead, as check_frames.py does,
with the machine free. Run after build_match.py --clip.

    python docs/prototypes/viewer3d/check_use.py [--window]
"""
import argparse
import io
import os
import re
from collections.abc import Callable

import numpy as np
from PIL import Image
from playwright.sync_api import Page, sync_playwright

from extract_pose import HERE
from trackviz.viewer.layers import PANEL

CPU = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
GPU = ["--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist"]
D3D12 = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
SIZES = ((1440, 810), (1920, 1080), (1180, 760), (390, 844))
FRAME = "new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))"
# the names over the players now, by shirt number and name, and those a list of slots should show:
# a name is off the picture where its player is
NAMES = """() => [...document.querySelectorAll('#tags .tag')]
  .filter((e) => e.style.display !== 'none' && e.querySelector('.n'))
  .map((e) => e.childNodes[1].textContent).sort()"""
SEEN = """(slots) => slots.filter((n) => {
  const h = replay.players[n].head, [x, y] = replay.project([h.x, h.y, h.z + 0.42]);
  return x > -60 && x < innerWidth + 60 && y > -30 && y < innerHeight + 30;
}).map((n) => replay.players[n].p.name).sort()"""
# where a player stands clear of the panel, the legend and the bar, and his slot; the first of
# `slots`, his body `z` metres over the turf
ON_PITCH = """([slots, z]) => { for (const n of slots) {
  const [x, y] = replay.project([...replay.players[n].xy, z]);
  const top = document.elementFromPoint(x, y);
  if (top && top.tagName === 'CANVAS') return [n, x, y]; } return null; }"""
OVERLAPS = """() => {
  const boxes = ['#panel', '#legend', '.bar', '.head', '#mark']
    .map((s) => [s, document.querySelector(s)])
    .filter(([, e]) => e && (e.offsetParent !== null || getComputedStyle(e).position === 'fixed'))
    .map(([s, e]) => [s, e.getBoundingClientRect()]).filter(([, r]) => r.width && r.height);
  const out = [];
  boxes.forEach(([a, p], i) => boxes.slice(i + 1).forEach(([b, q]) => {
    if (p.left < q.right - 1 && q.left < p.right - 1 && p.top < q.bottom - 1
      && q.top < p.bottom - 1) out.push(`${a} over ${b}`); }));
  boxes.forEach(([s, r]) => {
    if (r.left < -1 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1)
      out.push(`${s} past the window`); });
  return out; }"""
# a point of the turf with nobody near it and nothing of the page over it
BARE_TURF = """() => { for (let x = -40; x <= 40; x += 4) for (let y = -28; y <= 28; y += 4) {
  if (replay.players.some((p) => Math.hypot(p.xy[0] - x, p.xy[1] - y) < 4)) continue;
  const [u, v] = replay.project([x, y, 0]), top = document.elementFromPoint(u, v);
  if (top && top.tagName === 'CANVAS') return [u, v]; } return null; }"""
TABS = ("layers", "players", "clips", "whatif", "settings")


class Use:
    """The page under the mouse, and the cases read on it."""

    def __init__(self, page: Page) -> None:
        self.page, self.passed, self.failed = page, 0, []

    def case(self, name: str, steps: Callable[[], tuple[bool, str]]) -> None:
        try:
            ok, said = steps()
        except Exception as e:                   # a button that cannot be pressed is a failed case
            ok, said = False, f"{type(e).__name__}: {str(e).splitlines()[0]}"
        self.passed += bool(ok)
        self.failed += [] if ok else [name]
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {said}", flush=True)

    def js(self, code: str, arg: object = None) -> object:
        return self.page.evaluate(code, arg)

    def settle(self) -> None:
        self.js(FRAME)

    def click(self, selector: str) -> None:
        self.page.locator(selector).first.click(timeout=60000)
        self.settle()

    def tab(self, name: str) -> None:
        self.click(f"#tools [data-tab={name}]")

    def at(self, t: float) -> None:
        self.js(f"replay.setPlaying(false); replay.t = {t}; replay.snap()")
        self.page.wait_for_function(f"Math.abs(replay.drawn - {t}) < 1e-6", timeout=120000)
        self.settle()

    def on_pitch(self, slots: list[int], z: float = 0.9) -> tuple[int, float, float]:
        """The first of `slots` whose body the mouse can reach, and where."""
        found = self.js(ON_PITCH, [slots, z])
        assert found, f"none of {slots} is clear of the panel and the legend"
        return found

    def drag(self, start: tuple[float, float], to: tuple[float, float]) -> None:
        self.page.mouse.move(*start)
        self.page.mouse.down()
        self.page.mouse.move(*to, steps=6)
        self.settle()
        self.page.mouse.up()
        self.settle()

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        """The middle colour of the 5 px round a point of the window, as it shows."""
        shot = self.page.screenshot(clip={"x": round(x) - 2, "y": round(y) - 2, "width": 5,
                                          "height": 5}, timeout=120000)
        with Image.open(io.BytesIO(shot)) as im:
            return tuple(int(v) for v in np.median(np.asarray(im.convert("RGB")), (0, 1)))

    def legend(self) -> str:
        return self.page.locator("#legend").inner_text() if self.js(
            "document.getElementById('legend').childElementCount") else ""

    def active(self) -> set:
        return set(self.js("replay.turf.active"))

    def off(self) -> None:
        """Every layer off, everyone followed and the camera high, from the buttons."""
        self.tab("layers")
        for name in self.active():
            self.click(f"[data-layer={name}]")
        self.tab("players")
        self.click("[data-who=all]")
        self.tab("layers")


def panel(u: Use) -> None:
    def folds() -> tuple[bool, str]:
        pane = u.page.locator("[data-pane=layers]")
        there = pane.is_visible()
        u.click("#fold")
        gone = not pane.is_visible() and u.page.locator("#tools [data-tab=players]").is_visible()
        u.page.reload()
        u.page.wait_for_function("window.replay !== undefined", timeout=240000)
        u.js("replay.setPlaying(false)")
        kept = not pane.is_visible()
        u.tab("players")
        back = u.page.locator("[data-pane=players]").is_visible()
        u.tab("layers")
        return there and gone and kept and back, (
            f"open at first {there}, folded with its tabs left {gone}, still folded on the next "
            f"visit {kept}, opened by a tab {back}")
    u.case("the panel folds and comes back", folds)

    def tabs() -> tuple[bool, str]:
        seen = []
        for name in (*TABS[1:], TABS[0]):
            u.tab(name)
            seen.append([p for p in TABS if u.page.locator(f"[data-pane={p}]").is_visible()]
                        == [name])
        return all(seen), f"each of {len(seen)} tabs opens its own pane and no other"
    u.case("its tabs", tabs)


def layer_by_layer(u: Use) -> None:
    def one(name: str, label: str, line: str) -> Callable[[], tuple[bool, str]]:
        def steps() -> tuple[bool, str]:
            b = u.page.locator(f"[data-layer={name}]")
            told = b.get_attribute("title") == line
            u.click(f"[data-layer={name}]")
            on, text = u.active() == {name}, u.legend()
            first = text.splitlines()[0] if text else ""
            named = first == label or (name == "vision" and first.startswith("What "))
            u.page.locator(f"#legend [data-off={name}]").dispatch_event("pointerdown")
            u.settle()
            gone = not u.active() and not u.legend()
            return told and on and named and line in text and gone, (
                f"its line under the pointer {told}, on {on}, its legend says what it shows "
                f"{named and line in text}, off from the legend {gone}")
        return steps
    for name, said in PANEL.items():
        u.case(f"layer, {said.label}", one(name, said.label, said.line))

    def kinds() -> tuple[bool, str]:
        for name in ("pitch_control", "block", "marking"):
            u.click(f"[data-layer={name}]")
        three = u.active() == {"pitch_control", "block", "marking"}
        u.click("[data-layer=offside]")
        swapped = u.active() == {"pitch_control", "offside", "marking"}
        said = "Replaces Defensive block." in u.legend()
        heads = u.js("[...document.querySelectorAll('#legend h3')].map((h) => h.textContent)")
        u.off()
        return three and swapped and said and len(heads) == 3, (
            f"three on together {three}, a second one of the lines puts off the first {swapped} "
            f"and says so {said}, {len(heads)} legends")
    u.case("three layers at once, one of each kind", kinds)


def players(u: Use) -> None:
    def followed(slots: list[int]) -> tuple[bool, str]:
        names, want = u.js(NAMES), u.js(SEEN, slots)
        return names == want, f"names over {', '.join(names) or 'no one'}"

    def drawn() -> set:
        return {n for s in u.js("replay.turf.state('marking')") for pair in s["pairs"]
                for n in pair}

    def several() -> tuple[bool, str]:
        u.js("replay.setCam('tactical')")
        u.at(3.3)
        u.click("[data-layer=marking]")
        everyone = len(u.js("replay.turf.state('marking')")[0]["pairs"])
        u.tab("players")
        picked, ok, counts = [], True, []
        for n in (1, 3, 11, 15, 20):
            u.click(f"#picks [data-slot='{n}']")
            picked.append(n)
            right, _ = followed(picked)
            pairs = u.js("replay.turf.state('marking')")[0]["pairs"]
            ok &= right and all(set(p) & set(picked) for p in pairs)
            counts.append(len(pairs))
        listed = u.js("[...document.querySelectorAll('#picks [aria-pressed=true]')].map((b) => "
                      "Number(b.dataset.slot))")
        ok &= sorted(listed) == picked and "Shown for" in u.legend()
        return ok and counts[-1] < everyone, (
            f"five pressed one after another, each with its name over it and all five lit in the "
            f"list; links of who marks whom {counts}, of {everyone} for everyone")
    u.case("following several players", several)

    def ends() -> tuple[bool, str]:
        n = {}
        for end in ("from", "to", "both"):
            u.click(f"[data-ends={end}]")
            n[end] = len(u.js("replay.turf.state('marking')")[0]["pairs"])
        return 0 < n["from"] <= n["both"] and n["to"] <= n["both"] <= n["from"] + n["to"], (
            f"links from them {n['from']}, to them {n['to']}, all {n['both']}")
    u.case("their links by either end", ends)

    def let_go() -> tuple[bool, str]:
        u.click("#picks [data-slot='3']")
        u.click("#picks [data-slot='20']")
        fewer, said = followed([1, 11, 15])
        for n in (1, 11, 15):
            u.click(f"#picks [data-slot='{n}']")
        free = u.js("replay.who.slots") is None and not u.js(NAMES)
        lit = u.page.locator("[data-who=all]").get_attribute("aria-pressed") == "true"
        return fewer and free and lit and not u.page.locator("#ends").is_visible(), (
            f"two let go, {said}; with the last one gone everyone's layers are back "
            f"{free and lit}")
    u.case("letting them go", let_go)

    def teams() -> tuple[bool, str]:
        u.click("[data-who=home]")
        home, legend = u.js("replay.who.slots"), u.legend()
        u.click("#picks [data-slot='14']")
        more = u.js("replay.who.slots")
        u.click("[data-who=away]")
        both = u.js("replay.who.slots")
        u.click("[data-who=home]")
        away = u.js("replay.who.slots")
        u.click("[data-who=all]")
        return (sorted(home) == list(range(11)) and "Sydney FC" in legend and len(more) == 12
                and len(both) == 22 and sorted(away) == list(range(11, 22))
                and u.js("replay.who.slots") is None), (
            f"a team {len(home)}, with one of the other {len(more)}, both {len(both)}, the other "
            f"alone {len(away)}, then everyone")
    u.case("a team, a team and one more, and both", teams)

    def on_pitch() -> tuple[bool, str]:
        got = []
        for _ in range(3):
            n, x, y = u.on_pitch([i for i in range(22) if i not in got])
            u.page.mouse.click(x, y)
            u.settle()
            got.append(n)
        slots = u.js("replay.who.slots")
        u.page.mouse.move(5, 5)
        u.settle()
        right, said = followed(slots)
        n, x, y = u.on_pitch(got)
        u.page.mouse.click(x, y)
        u.settle()
        fewer = len(u.js("replay.who.slots"))
        u.click("[data-who=all]")
        return len(slots) == 3 and right and fewer == 2, (
            f"three pressed on the pitch, {said}; pressed again, {fewer} left")
    u.case("following players on the pitch", on_pitch)

    def whose() -> tuple[bool, str]:
        u.tab("layers")
        u.click("[data-layer=vision]")
        u.tab("players")
        seen = []
        for n in (2, 8, 17):
            u.click(f"#picks [data-slot='{n}']")
            name = u.js("(n) => replay.players[n].p.name.replace(/^.\\. /, '')", n)
            seen.append(f"What {name} sees" in u.legend()
                        and name in u.page.locator("#cam-eyes").text_content())
        u.click("#cam-eyes")
        eyes = not u.js("[...document.querySelectorAll('#tags .tag')].some((e) => "
                        "e.style.display !== 'none')")
        u.click("[data-cam=broadcast]")
        u.off()
        return all(seen) and eyes, (f"the vision and the view go to the last one pressed, {seen}; "
                                    f"from their eyes no word is in the way {eyes}")
    u.case("whose view it is", whose)


def what_if(u: Use) -> None:
    u.at(1.0)
    u.tab("whatif")
    lit = ("[...document.querySelectorAll('#search-who [aria-pressed=true]')]"
           ".map((b) => b.textContent)")

    def wait() -> None:
        u.page.wait_for_function("replay.whatif.settled", timeout=240000)
        u.settle()

    def value() -> float:
        return float(re.search(r"Now\s+([\d.]+)", u.legend()).group(1))

    def numbers() -> tuple[bool, str]:
        values, moved = [], []
        for n in ("1", "2", "3"):
            u.click(f"[data-count='{n}']")
            wait()
            values.append(value())
            moved.append(len(u.js(lit)))
            names = u.js(NAMES)
            assert len(names) == int(n), f"{names} named for {n}"
        was = float(re.search(r"As it was\s+([\d.]+)", u.legend()).group(1))
        ok = moved == [1, 2, 3] and was > values[0] >= values[1] >= values[2]
        return ok, f"{was} m² as it was; with one, two and three moved {values}"
    u.case("what if one, two and three move", numbers)

    def everyone() -> tuple[bool, str]:
        u.click("[data-count=all]")
        playing = not u.js("replay.whatif.settled")
        u.js("replay.whatif.step(1000)")
        u.settle()
        return playing and len(u.js(lit)) == 11, f"the search plays {playing}, ends at {value()} m²"
    u.case("what if they all move", everyone)

    def by_name() -> tuple[bool, str]:
        u.click("#search-real")
        chips, counts = u.page.locator("#search-who button"), []
        for i in (4, 7, 9, 10):
            chips.nth(i).click()
            wait()
            counts.append(len(u.js(lit)))
        last = u.js(lit)
        chips.nth(10).click()
        wait()
        fewer = len(u.js(lit))
        said = u.page.locator("#search-note").text_content()
        return counts == [1, 2, 3, 3] and fewer == 2 and bool(said), (
            f"names pressed one after another {counts}, a fourth takes the first one's place "
            f"({', '.join(last)}), one let go {fewer}; {said}")
    u.case("what if, by name", by_name)

    def on_pitch() -> tuple[bool, str]:
        u.click("#search-real")
        u.js("replay.setCam('tactical'); replay.snap()")
        u.settle()
        n, x, y = u.on_pitch(list(range(11, 22)))
        u.page.mouse.click(x, y)
        wait()
        one = len(u.js(lit))
        return one == 1 and u.js("replay.who.slots") is None, (
            f"a defender pressed on the pitch {one}")
    u.case("what if, on the pitch", on_pitch)

    def back() -> tuple[bool, str]:
        u.click("#search-real")
        real = not u.js("replay.whatif.on") and not u.page.locator("#search-real").is_visible()
        u.click("[data-count='2']")
        wait()
        u.click("#play")
        u.page.wait_for_function("!replay.whatif.on", timeout=60000)
        u.js("replay.setPlaying(false)")
        u.tab("layers")
        u.click("[data-layer=block]")
        ok = "Defensive block" in u.legend()
        u.off()
        return real and ok, f"by its button {real}, and by playing on, with the layers back {ok}"
    u.case("back to the real positions", back)


def board(u: Use) -> None:
    spot = "replay.project([0, 0, 0])"

    def there() -> tuple[bool, str]:
        u.js("replay.setCam('tactical')")
        u.at(3.3)
        before = u.js(spot)
        u.click("[data-view='2d']")
        flat, corners = u.js("replay.board.on"), u.js(
            "[[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => replay.project("
            "[a * replay.D.match.pitch[0] / 2, b * replay.D.match.pitch[1] / 2, 0]))")
        (ax, ay), (bx, by), (cx, cy), (dx, dy) = corners
        straight = abs(ay - by) < 1 and abs(bx - cx) < 1 and abs(ax - dx) < 1 and cy < by
        whole = min(ax, dx) > 0 and max(bx, cx) < 1440 and min(cy, dy) > 0 and max(ay, by) < 810
        bodies = u.js("replay.players.filter((p) => p.mesh.visible).length")
        cams = u.page.locator("#cams").is_visible()
        u.click("[data-view='3d']")
        u.js("replay.snap()")
        u.settle()
        back = max(abs(a - b) for a, b in zip(before, u.js(spot))) < 2
        return flat and straight and whole and bodies == 0 and not cams and back, (
            f"the whole pitch from above, square {straight} and in the window {whole}, {bodies} "
            f"bodies and no cameras {not cams}; back where the camera was {back}")
    u.case("to the board and back", there)

    def looks() -> tuple[bool, str]:
        for name in list(u.active()):
            u.click(f"[data-layer={name}]")
        turf3d = u.pixel(*u.js(BARE_TURF))
        u.click("[data-view='2d']")
        seen = {}
        for name in ("turf", "white", "black"):
            u.click(f"[data-look={name}]")
            u.settle()
            seen[name] = u.pixel(*u.js(BARE_TURF))
        near = {n: max(abs(a - b) for a, b in zip(seen[n], c)) <= 2
                for n, c in (("black", (18, 18, 18)), ("white", (255, 255, 255)))}
        green = seen["turf"][1] > seen["turf"][0] + 20 and seen["turf"][1] > seen["turf"][2] + 20
        u.click("[data-view='3d']")
        u.js("replay.snap()")
        u.settle()
        back = turf3d[1] > turf3d[2] + 20 and u.js("replay.look") == "turf"
        offered = not u.page.locator("[data-look='white']").is_visible()
        u.click("[data-look='black']")
        u.settle()
        night = u.pixel(*u.js(BARE_TURF))
        dark = max(night) < 40 and u.js("replay.look") == "black"
        u.click("[data-look='turf']")
        u.settle()
        kept = u.js("replay.board.look") == "black" and u.js("replay.look") == "turf"
        return all(near.values()) and green and back and offered and dark and kept, (
            f"black {seen['black']}, white {seen['white']} and turf {seen['turf']} at a bare point "
            f"of the board, the figures' own black and white {near}; the 3D opens on its turf "
            f"{back}, offers no white {offered} and goes dark {night}; each view keeps its own "
            f"{kept}")
    u.case("the pitch black, white or turf on the board, black or turf in 3D", looks)

    def closer() -> tuple[bool, str]:
        u.click("[data-view='2d']")
        wide, (x, y) = u.js("replay.board.px"), u.js(BARE_TURF)
        under = "([x, y]) => replay.project([0, 0, 0]).concat([x, y])"
        u.page.mouse.move(x, y)
        for _ in range(3):
            u.page.mouse.wheel(0, -300)
        u.settle()
        near, (cx, cy, *_) = u.js("replay.board.px"), u.js(under, [x, y])
        u.drag((x, y), (x + 120, y + 70))
        (px, py, *_) = u.js(under, [x, y])
        moved = not u.js("replay.moved.on") and abs(px - cx - 120) < 2 and abs(py - cy - 70) < 2
        for _ in range(12):
            u.page.mouse.wheel(0, 300)
        u.settle()
        out = abs(u.js("replay.board.px") - wide) < 1e-6
        return near > 2 * wide and moved and out, (
            f"the wheel takes {wide:.1f} px a metre to {near:.1f} and back {out}; the pitch "
            f"dragged follows the mouse and moves no one {moved}")
    u.case("closer on the board, and along it", closer)

    def layers() -> tuple[bool, str]:
        bad = []
        u.tab("layers")
        for name in PANEL:
            u.click(f"[data-layer={name}]")
            if u.active() != {name} or not u.legend():
                bad.append(name)
            u.click(f"[data-layer={name}]")
        n, x, y = u.on_pitch(list(range(22)), 0)
        u.page.mouse.click(x, y)
        u.settle()
        follows = u.js("replay.who.slots") == [n]
        u.page.mouse.click(x, y)
        u.settle()
        return not bad and follows and u.js("replay.who.slots") is None, (
            f"{len(PANEL)} layers on it, off: {bad or 'none'}; a player pressed is followed "
            f"{follows}")
    u.case("the layers and the players on the board", layers)


def by_hand(u: Use) -> None:
    def stood(n: int) -> list:
        return u.js("(n) => [...replay.players[n].xy]", n)

    def far(a: list, b: list) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def on_board() -> tuple[bool, str]:
        u.click("[data-layer=offside]")
        u.click("[data-layer=dominant_regions]")
        n, x, y = u.on_pitch(list(range(11, 22)), 0)
        before, px = stood(n), u.js("replay.board.px")
        rest = [stood(i) for i in range(22) if i != n]
        u.drag((x, y), (x + 60, y - 40))
        went = far(stood(n), [before[0] + 60 / px, before[1] + 40 / px])
        others = max(far(a, b) for a, b in zip(rest, (stood(i) for i in range(22) if i != n)))
        said = "Players moved" in u.legend() and u.js(NAMES) != []
        off = {b for b in PANEL if u.page.locator(f"[data-layer={b}]").is_disabled()}
        ok = off == set(PANEL) - {"offside", "vision", "dominant_regions"}
        m = u.on_pitch([i for i in range(22) if i != n], 0)
        u.drag(m[1:], (m[1] - 50, m[2] + 30))
        two = u.js("replay.moved.offset.filter((o) => o).length")
        reads = u.js("[replay.moved.reading.line, replay.moved.cells.length]")
        return went < 0.2 and others < 1e-6 and said and ok and two == 2 and reads[1] == 22, (
            f"dropped {went:.2f} m from the mouse, the others still {others < 1e-6}, said and "
            f"named {said}, {len(off)} layers not offered {ok}, two moved {two}, the line at "
            f"{reads[0]}")
    u.case("players moved on the board", on_board)

    def in_both() -> tuple[bool, str]:
        kept = [stood(i) for i in range(22)]
        u.click("[data-view='3d']")
        same = max(far(a, stood(i)) for i, a in enumerate(kept)) < 1e-6
        moved = u.js("replay.moved.on")
        u.tab("whatif")
        note = u.page.locator("#search-note").text_content()
        u.click("#search-real")
        real = not u.js("replay.moved.on") and not any(
            u.page.locator(f"[data-layer={b}]").is_disabled() for b in PANEL)
        return same and moved and real and note.count("\xa0m") == 2, (
            f"in 3D they stand where they were left {same and moved}; {note} Back by the button, "
            f"every layer offered again {real}")
    u.case("moved players in 3D, and back", in_both)

    def in_three() -> tuple[bool, str]:
        u.js("replay.setCam('tactical'); replay.snap()")
        u.settle()
        _, x, y = u.on_pitch(list(range(22)))
        spot = u.js("replay.project([0, 0, 0])")
        # over the bar at the foot of the window, whose edge the first player stands near
        u.drag((x, y), (x + 70, y + 10))
        went = u.js("replay.moved.offset.filter((o) => o).map((o) => Math.hypot(...o))")
        moved, still = sum(went), u.js("replay.project([0, 0, 0])") == spot
        u.click("#play")
        u.page.wait_for_function("!replay.moved.on", timeout=60000)
        u.js("replay.setPlaying(false)")
        u.tab("layers")
        u.at(3.3)
        n, x, y = u.on_pitch(list(range(22)))
        u.drag((x, y), (x + 70, y + 10))
        turned = not u.js("replay.moved.on") and u.page.locator(
            "[data-cam=free]").get_attribute("aria-pressed") == "true"
        return len(went) == 1 and 1 < moved < 30 and still and turned, (
            f"with the what if open a drag takes the player {moved:.1f} m and the camera stays "
            f"{still}; playing on puts him back, and with it closed a drag turns the camera "
            f"{turned}")
    u.case("players moved in 3D", in_three)

    def from_search() -> tuple[bool, str]:
        u.tab("whatif")
        u.click("[data-count='2']")
        u.page.wait_for_function("replay.whatif.settled", timeout=240000)
        u.settle()
        u.click("[data-view='2d']")
        found = u.js("replay.players.map((p) => [...p.xy])")
        n, x, y = u.on_pitch(list(range(11)), 0)
        u.drag((x, y), (x + 40, y))
        now = u.js("replay.players.map((p) => [...p.xy])")
        kept = max(far(a, b) for i, (a, b) in enumerate(zip(found, now)) if i != n)
        count = u.js("replay.moved.offset.filter((o) => o).length")
        u.click("#search-real")
        u.click("[data-view='3d']")
        u.off()
        return kept < 1e-3 and count >= 2, (
            f"one more moved on from where the search left them, {count} moved and the rest "
            f"within {kept * 100:.2f} cm")
    u.case("on from the best move", from_search)


def clips(u: Use) -> None:
    what = "replay.clips.what.findIndex(([, label]) => label === {!r})"

    def pick(label: str) -> None:
        u.page.select_option("#clip-what", str(u.js(what.format(label))))
        u.settle()

    def ended() -> None:
        u.page.wait_for_function(
            "replay.clips.playing && replay.t >= replay.clips.playing.to - 1e-6", timeout=240000)
        u.settle()

    def one() -> tuple[bool, str]:
        u.click("[data-layer=block]")
        u.tab("clips")
        pick("Every run")
        runs = u.js("replay.clips.list")
        u.page.locator("#clips .clip").first.click()
        u.page.wait_for_function("replay.clips.playing !== null", timeout=60000)
        clip, run = u.js("replay.clips.playing"), runs[0]
        on = u.active() == {"block", "runs"} and u.js(
            "replay.who.slots.map((n) => replay.players[n].p.id)") == [run["player"]["id"]]
        said = run["said"][0] in u.page.locator("#reel-said").inner_text()
        ended()
        stops = u.js("replay.t") == clip["to"]
        u.click("[data-reel='0']")
        back = u.active() == {"block"} and u.js("replay.who.slots") is None
        return on and said and stops and back, (
            f"{' '.join(run['said'])}: its layer and its player alone {on}, said over the bar "
            f"{said}, stops at its end {stops}, and left, what was on is back {back}")
    u.case("a play from the list", one)

    def several() -> tuple[bool, str]:
        u.js("replay.setPlaying(false)")
        for i in (0, 2):
            u.page.locator("#clips .add").nth(i).click()
        pick("Goals")
        u.page.locator("#clips .add").first.click()
        u.click("[data-list=mine]")
        u.page.locator(".note-in").nth(1).click()
        u.page.keyboard.type("Look at the far side")
        want = u.js("replay.clips.mine.map((m) => m.id)")
        u.page.reload()
        u.page.wait_for_function("window.replay !== undefined", timeout=240000)
        u.js("replay.setPlaying(false)")
        u.tab("clips")
        u.click("[data-list=mine]")
        there = u.js("replay.clips.list.map((c) => c.id)") == want and u.page.locator(
            ".note-in").nth(1).input_value() == "Look at the far side"
        u.click("[data-do=play]")
        seen = []
        for i in range(len(want)):
            u.page.wait_for_function(f"replay.clips.playing?.i === {i}", timeout=240000)
            seen.append(u.js("replay.clips.playing.id"))
        ended()
        u.click("[data-reel='0']")
        u.page.locator("[data-do=clear]").dblclick()
        kept = u.js("replay.clips.mine.length") == 3
        u.page.wait_for_function("!document.querySelector('[data-do=clear]').dataset.sure")
        u.page.locator("[data-do=clear]").click()
        u.page.wait_for_timeout(500)
        u.page.locator("[data-do=clear]").click()
        empty = kept and u.js("replay.clips.mine.length") == 0
        u.click("[data-list=all]")
        u.off()
        return there and seen == want and len(want) == 3 and empty, (
            f"three kept, there on the next visit with their note {there}, played in a row "
            f"{seen == want}, and emptied by two presses and not by a double click {empty}")
    u.case("My clips", several)

    def filters() -> tuple[bool, str]:
        every = u.js("replay.events.length")
        drawn = {"passing_option": "options", "off_ball_run": "runs", "on_ball_engagement": "press"}
        kept, lit = [], []
        u.tab("clips")
        for label, kind in u.js("replay.D.presets.map((p) => [p.words, p.type])"):
            # one whose events all start before the clip has no play to list
            if u.js(what.format(label)) < 0:
                continue
            pick(label)
            kept.append(u.js("replay.events.length"))
            lit.append(u.active() == {v for k, v in drawn.items() if k == kind}
                       and "a filter by SkillCorner" in u.legend())
        u.page.locator("#legend [data-unfilter]").dispatch_event("pointerdown")
        u.settle()
        back = u.js("replay.events.length") == every and not u.active()
        u.tab("layers")
        return bool(kept) and back and all(lit) and all(k <= every for k in kept), (
            f"{every} events, with each filter {kept}, each said in the legend with the layer "
            f"that draws it on {all(lit)}, and all back from the legend {back}")
    u.case("SkillCorner's filters", filters)


def rest(u: Use) -> None:
    def settings() -> tuple[bool, str]:
        u.js("replay.setCam('tactical')")
        u.at(3.3)
        u.click("[data-layer=options]")
        words = ("[...document.querySelectorAll('#tags .option')]"
                 ".filter((e) => e.style.display !== 'none').length")
        u.tab("settings")
        u.click("#numbers")
        names = u.js(NAMES) == u.js(SEEN, list(range(22)))
        u.click("#numbers")
        none = not u.js(NAMES)
        before = u.js(words)
        u.click("#labels")
        quiet = u.js(words)
        u.click("#labels")
        u.click("#estimated")
        rings, grey = u.js("[replay.players.filter((p) => p.ring.visible).length, "
                           "replay.players.filter((p) => p.estimated > 0.5).length]")
        u.click("#estimated")
        levels = []
        for level in ("high", "light"):
            u.click(f"[data-level={level}]")
            levels.append(u.js("replay.level") == level)
        u.off()
        return (names and none and before > 0 and quiet == 0 and rings == grey > 0
                and all(levels)), (
            f"the names {names}, the words on the pitch {before} and off {quiet}, {rings} rings "
            f"for {grey} estimated players, the picture's levels {all(levels)}")
    u.case("the settings", settings)

    def cards() -> tuple[bool, str]:
        u.js("replay.setCam('broadcast')")
        u.at(3.5)
        u.click("[data-layer=options]")
        x, y = u.js("""() => { const p = replay.players;
          for (const [a, b] of replay.who.native.options) for (const m of [0.5, 0.6, 0.4, 0.7]) {
            const at = [0, 1].map((c) => p[a].xy[c] * (1 - m) + p[b].xy[c] * m);
            const [x, y] = replay.project([...at, 0]), top = document.elementFromPoint(x, y);
            if (top && top.tagName === 'CANVAS') return [x, y]; } }""")
        u.page.mouse.move(x, y)
        u.settle()
        card = u.page.locator("#card")
        short = card.locator("dt").count() if card.is_visible() else 0
        u.page.mouse.click(x, y)
        u.page.mouse.move(700, 300)
        u.settle()
        kept, full = card.is_visible(), card.locator("dt").count()
        u.page.keyboard.press("Escape")
        u.settle()
        gone = not card.is_visible()
        u.page.locator(".tick").first.hover()
        tick = card.is_visible()
        u.page.mouse.move(700, 300)
        u.off()
        return 0 < short <= 6 and kept and full >= short and gone and tick, (
            f"{short} rows under the pointer, {full} once pressed, kept {kept}, let go with "
            f"Escape {gone}, a pass on the timeline has its own {tick}")
    u.case("the events' cards", cards)

    def cameras() -> tuple[bool, str]:
        spot = "replay.project([0, 0, 0]).map((v) => Math.round(v))"
        seen = []
        for cam in ("broadcast", "tactical", "behind", "eyes", "free"):
            u.click(f"[data-cam={cam}]")
            u.js("replay.snap()")
            u.settle()
            seen.append(tuple(u.js(spot)))
        before = u.js("replay.who.slots")
        free = u.page.locator("[data-cam=free]")
        turned = True
        for cam in ("free", "broadcast", "tactical"):      # dragged from any camera, it is freed
            u.click(f"[data-cam={cam}]")
            u.js("replay.snap()")
            u.settle()
            was = tuple(u.js(spot))
            u.page.mouse.move(640, 620)
            u.page.mouse.down()
            u.page.mouse.move(760, 560, steps=4)
            u.page.mouse.up()
            u.settle()
            turned &= (tuple(u.js(spot)) != was and u.js("replay.who.slots") == before
                       and free.get_attribute("aria-pressed") == "true")
        u.click("[data-cam=broadcast]")
        u.js("replay.snap()")
        u.page.mouse.move(640, 620)
        u.page.mouse.wheel(0, -400)
        u.settle()
        turned &= free.get_attribute("aria-pressed") == "true"
        line = u.page.locator("[data-cam=line]")
        hidden = not line.is_visible()
        u.click("[data-layer=offside]")
        shown = line.is_visible()
        u.click("[data-cam=line]")
        u.click("[data-layer=offside]")
        left = not line.is_visible() and u.page.locator("[data-cam=broadcast]").get_attribute(
            "aria-pressed") == "true"
        return len(set(seen[:4])) == 4 and turned and hidden and shown and left, (
            f"{len(set(seen))} views, the picture turned by dragging and by the wheel from any of "
            f"them, no one followed by it {turned}, the offside line's there only with its layer "
            f"{hidden and shown and left}")
    u.case("the cameras", cameras)

    def playback() -> tuple[bool, str]:
        now = "replay.t"
        u.at(1.0)
        u.click("#play")
        u.page.wait_for_function("replay.t > 1.2", timeout=60000)
        u.click("#play")
        paused = u.js(now)
        u.settle()
        still = u.js(now) == paused
        u.page.keyboard.press("Space")
        u.page.wait_for_function(f"replay.t > {paused} + 0.2", timeout=60000)
        u.page.keyboard.press("Space")
        a = u.js(now)
        u.page.keyboard.press("ArrowRight")
        b = u.js(now)
        u.page.keyboard.press("ArrowLeft")
        u.page.keyboard.press("ArrowLeft")
        c = u.js(now)
        u.click("#fwd")
        d = u.js(now)
        # a layer pressed with the mouse keeps the focus: Space is the play's, not the layer's
        u.click("[data-layer=block]")
        on = u.active()
        u.page.keyboard.press("Space")
        u.settle()
        space = u.active() == on
        u.page.keyboard.press("Space")
        u.settle()
        u.off()
        u.click(".tick.goal")
        u.settle()
        goal = u.js(now)
        box = u.page.locator("#scrub").bounding_box()
        u.page.mouse.click(box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2)
        u.settle()
        quarter = u.js(now) / u.js("replay.D.windows[0].dur")
        slow = []
        for s in ("0.25", "0.5", "1"):
            u.click(f"[data-speed='{s}']")
            slow.append(u.js("replay.speed") == float(s))
        return (still and b > a > c and d > c and space and goal > 6 and abs(quarter - 0.25) < 0.03
                and all(slow)), (
            f"play and pause {still}, frame by frame {b > a > c and d > c}, Space after pressing a "
            f"layer leaves it on {space}, the goal's mark at {goal:.1f} s, the bar's quarter at "
            f"{quarter:.2f}, the speeds {all(slow)}")
    u.case("the playback", playback)

    def saved() -> tuple[bool, str]:
        with u.page.expect_download(timeout=120000) as d:
            # the picture is drawn and written on the press, 10 to 16 s of it on the CPU
            u.page.locator("#save-btn").click(timeout=120000)
        return d.value.suggested_filename.endswith(".png"), d.value.suggested_filename
    u.case("a frame saved", saved)

    def sizes() -> tuple[bool, str]:
        found = {}
        for layers in (("block", "pitch_control", "marking"),):
            for name in layers:
                u.click(f"[data-layer={name}]")
        for w, h in SIZES:
            u.page.set_viewport_size({"width": w, "height": h})
            u.settle()
            u.settle()
            if w < 820:
                u.click("#fold")
            for tab in TABS:
                if w >= 820:
                    u.tab(tab)
                over = u.js(OVERLAPS)
                if over:
                    found[f"{w}x{h} {tab}"] = over
        u.page.set_viewport_size({"width": 1440, "height": 810})
        u.settle()
        u.tab("layers")
        u.off()
        return not found, (f"{len(SIZES)} windows with three layers on; "
                           f"{found or 'nothing over anything'}")
    u.case("at four sizes of window", sizes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", action="store_true", help="on the NVIDIA card, in a window")
    args = parser.parse_args()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = (p.chromium.launch(headless=False, args=GPU, env={**os.environ, **D3D12})
                   if args.window else p.chromium.launch(args=CPU))
        page = browser.new_page(viewport={"width": 1440, "height": 810}, accept_downloads=True)
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto((HERE / "klimala_goal.html").as_uri() + "?level=light", timeout=240000)
        page.wait_for_function("window.replay !== undefined", timeout=240000)
        u = Use(page)
        u.js("replay.setPlaying(false)")
        u.settle()
        for part in (panel, layer_by_layer, players, what_if, board, by_hand, clips, rest):
            part(u)
        browser.close()
    print(f"{u.passed} of {u.passed + len(u.failed)} use cases pass; off: "
          f"{', '.join(u.failed) or 'none'}")
    print("\n".join(errors) or "no console errors and no page errors")


if __name__ == "__main__":
    main()
