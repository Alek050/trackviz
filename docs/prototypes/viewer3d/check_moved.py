"""What the page reads again of a frame with players moved, the offside line and the part of the
pitch each player is the nearest to, against the package's own on the same positions.

The page of the whole match is opened headless and taken to WINDOWS of its windows at seeded
random; on FRAMES pose frames of each, players are moved through the page's own move in six ways:
nobody (one player put where he is), the second-last opponent, an attacker put past the line, a
player off the pitch, five at once and a whole defence sent back. The reference is
`trackviz.offside.positions` on the bodies' extents the window's binary carries, each moved with
his player, and mplsoccer's Voronoi, which `trackviz.dominant_regions` draws, on the positions the
page says it used, themselves read against the binary's. It compares the line, who is past it,
the owner of POINTS points of the pitch and each region's area.

It fails if the line is further off than the binary's rounding (LINE_M: the extents travel to the
centimetre and the ball to the millimetre), if one player is past the line on one side and not on
the other, if a point falls in another player's region, or if one of the cases that have to be
there is not: the ball in the air, the line set by a defender, by the ball and by the halfway
line, and someone offside. `--clip` reads the goal's clip instead, which need not have them all.

    python docs/prototypes/viewer3d/check_moved.py [--clip]
"""
import argparse
import base64
import functools
import http.server
import sys
import threading
from collections import Counter

import numpy as np
import pandas as pd
from mplsoccer import Pitch
from playwright.sync_api import sync_playwright

from extract_pose import HERE, MID
from trackviz import offside
from trackviz.io import skillcorner as sc
from trackviz.pose import POSE_FPS
from trackviz.viewer import pack

WINDOWS, FRAMES, POINTS = 8, 40, 400
LINE_M, STOOD_M, AREA_M2 = 0.0056, 0.0051, 0.01
WAYS = ("nobody", "the second-last opponent", "an attacker past the line", "one off the pitch",
        "five at once", "a defence sent back")
THERE = ("the ball in the air", "the line set by a defender", "the line set by the ball",
         "the line set by the halfway line", "someone offside")
READ = """async ([start, cases]) => { await replay.go(start); return cases.map(([t, to]) => {
  replay.moved.real(); replay.t = t;
  for (const [n, x, y] of to) replay.moved.to(n, x, y);
  const { reading, cells, xy, offset } = replay.moved;
  return { line: reading.line, beyond: reading.ahead.map((a) => a[0]), cells, xy,
    offset: offset.map((o) => o ?? [0, 0]), ball: replay.ballAt(t) }; }); }"""


def moves(way: str, rng: np.random.Generator, xy: np.ndarray, along: np.ndarray, mine: np.ndarray,
          played: int, s: int, half: tuple[float, float]) -> dict[int, np.ndarray]:
    """Who is moved in `way` and where to, by slot."""
    theirs = np.flatnonzero(~mine)
    setter = theirs[np.argsort(-along[theirs], kind="stable")[1]]
    if way == "the second-last opponent":
        return {setter: xy[setter] + rng.uniform(-12, 12, 2)}
    if way == "an attacker past the line":
        n = rng.choice(np.flatnonzero(mine & (np.arange(len(mine)) != played)))
        past = max(along[setter], 0) - along[n] + rng.uniform(0.2, 8)
        return {n: xy[n] + [s * past, 0]}
    if way == "one off the pitch":
        return {rng.integers(len(mine)): np.array([rng.choice([-1, 1]) * (half[0] + 3),
                                                   rng.uniform(-half[1], half[1])])}
    if way == "five at once":
        return {n: xy[n] + rng.uniform(-10, 10, 2) for n in rng.choice(len(mine), 5, False)}
    if way == "a defence sent back":
        return {n: xy[n] - [s * rng.uniform(20, 60), 0] for n in theirs}
    return {0: xy[0]}


def area(p: np.ndarray) -> float:
    q = np.roll(p, -1, axis=0)
    return abs((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum()) / 2


def outside(poly: np.ndarray, p: np.ndarray) -> int:
    """How many of the points `p` fall out of a convex polygon, whichever way it turns."""
    q = np.roll(poly, -1, axis=0)
    cross = ((q[:, 0] - poly[:, 0])[:, None] * (p[:, 1] - poly[:, 1][:, None])
             - (q[:, 1] - poly[:, 1])[:, None] * (p[:, 0] - poly[:, 0][:, None]))
    return int((~((cross >= -1e-9).all(0) | (cross <= 1e-9).all(0))).sum())


class Reading:
    """The page's readings of the moved frames set against the package's, window by window."""

    def __init__(self, match: sc.Match) -> None:
        self.match, self.half = match, (match.pitch_length / 2, match.pitch_width / 2)
        self.rng, self.seen = np.random.default_rng(11), Counter()
        self.pitch = Pitch(pitch_type="skillcorner", pitch_length=match.pitch_length,
                           pitch_width=match.pitch_width)
        self.line = self.stood = self.area = 0.0
        self.frames = self.calls = self.owner = 0

    def cases(self, meta: dict, a: dict, law: dict, t0: float) -> tuple[list, list]:
        """The frames of a window to move players on, each in every way: what the page is told, and
        what the reference needs of it."""
        side = self.match.roster.set_index("player_id").loc[meta["players"], "team"].to_numpy()
        judged = [k for k in range(meta["pose_frames"]) if law["played"][k] >= 0]
        told, kept = [], []
        for k in self.rng.choice(judged, min(FRAMES, len(judged)), replace=False):
            local = (k + meta["offset"]) / POSE_FPS
            f = min(int(round(local * sc.FPS)), meta["frames"] - 1)
            s, played = law["attack"][k], law["played"][k]
            xy, (low, high) = a["xy"][f] / 100.0, a["extent"][k].T / 100.0
            for way in WAYS:
                to = moves(way, self.rng, xy, np.where(s > 0, high, -low), side == side[played],
                           played, s, self.half)
                told.append([t0 + local, [[int(n), *map(float, p)] for n, p in to.items()]])
                kept.append((k, abs(local * sc.FPS - f) < 1e-6, f, side, way))
        return told, kept

    def compare(self, meta: dict, a: dict, law: dict, kept: list, got: list) -> None:
        for (k, whole, f, side, way), page in zip(kept, got):
            off, xy = np.array(page["offset"]), np.array(page["xy"])
            if whole:                        # on a tracked frame the page adds nothing of its own
                self.stood = max(self.stood, np.abs(a["xy"][f] / 100.0 + off - xy).max())
            played = law["played"][k]
            (low, high), team = a["extent"][k].T / 100.0, self.match.team_ids[side[played]]
            ref = offside.positions(
                pd.DataFrame({"frame_id": [0], "ball_x": [page["ball"][0]],
                              "ball_poss_team_id": pd.array([team], "Int64"),
                              "ball_poss_player_id": pd.array([meta["players"][played]], "Int64")}),
                pd.DataFrame({"frame_id": 0, "period": meta["period"],
                              "player_id": meta["players"], "team": side, "x": xy[:, 0],
                              "x_min": low + off[:, 0], "x_max": high + off[:, 0]}), self.match)
            self.frames += 1
            self.line = max(self.line, abs(page["line"] - ref["line_x"].iloc[0]))
            past = np.flatnonzero(ref["offside"].to_numpy()).tolist()
            self.calls += sorted(page["beyond"]) != past
            by = {"halfway": "the halfway line", "ball": "the ball", "defender": "a defender"}
            self.seen.update([way, f"the line set by {by[ref['line_by'].iloc[0]]}"]
                             + ["the ball in the air"] * (law["held"][k] is not None)
                             + ["someone offside"] * bool(past))
            self.regions(page["cells"], xy, side)

    def regions(self, cells: list, xy: np.ndarray, side: np.ndarray) -> None:
        hx, hy = self.half
        at = xy.clip([-hx, -hy], [hx, hy])
        pts = np.c_[self.rng.uniform(-hx, hx, POINTS), self.rng.uniform(-hy, hy, POINTS)]
        near = np.linalg.norm(pts[:, None] - at[None], axis=-1).argmin(1)
        self.owner += sum(outside(np.array(cells[n]), pts[near == n]) for n in np.unique(near))
        theirs = self.pitch.voronoi(xy[:, 0], xy[:, 1], side == "home")
        for team, polygons in zip(("home", "away"), theirs):
            for n, polygon in zip(np.flatnonzero(side == team), polygons):
                p = np.array(polygon, float)
                turn = np.argsort(np.arctan2(*(p - p.mean(0)).T))
                self.area = max(self.area, abs(area(np.array(cells[n])) - area(p[turn])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", action="store_true", help="the goal's clip, not the match")
    args = parser.parse_args()
    name = "klimala_goal.html" if args.clip else "match.html"
    index = pack.page_data(HERE / name)
    reading, errors = Reading(sc.read_match(MID)), []
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler,
                                            directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                          "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 640, "height": 360})
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(f"http://127.0.0.1:{server.server_port}/{name}?level=light", timeout=240000)
        page.wait_for_function("window.replay !== undefined", timeout=240000)
        page.evaluate("replay.setPlaying(false)")
        of = index["windows"]
        for i in sorted(reading.rng.choice(len(of), min(WINDOWS, len(of)), replace=False)):
            w = of[i]
            blob = base64.b64decode(w["inline"]) if w["inline"] else (HERE / w["file"]).read_bytes()
            meta, arrays, _, extra = pack.decode(blob)
            if not any(n >= 0 for n in extra["offside"]["played"]):
                continue                     # the ball is dead in all of it: no one is judged
            told, kept = reading.cases(meta, arrays, extra["offside"], w["t0"])
            reading.compare(meta, arrays, extra["offside"], kept,
                            page.evaluate(READ, [w["t0"], told]))
            print(f"window {i}: {len(told)} frames with players moved", flush=True)
        browser.close()
    server.shutdown()
    r = reading
    missing = [] if args.clip else [c for c in THERE if not r.seen[c]]
    print("\n".join(f"  {k}: {r.seen[k]}" for k in (*WAYS, *THERE)))
    ok = (r.frames > 0 and r.line <= LINE_M and r.stood <= STOOD_M and r.area <= AREA_M2
          and not r.calls and not r.owner and not missing and not errors)
    print(f"{'PASS' if ok else 'FAIL'}  {r.frames} frames with players moved: the line within "
          f"{r.line * 100:.2f} cm of the package's, who is past it different on {r.calls}; "
          f"{r.owner} of {r.frames * POINTS} points of the pitch in another player's region, each "
          f"region's area within {r.area:.4f} m2 of mplsoccer's; the positions within "
          f"{r.stood * 100:.2f} cm of the window's; cases missing: {', '.join(missing) or 'none'}")
    print("\n".join(errors) or "no console errors and no page errors")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
