"""Each port of the page (src/trackviz/viewer/ports) against the package's layer on frames with
players moved, so a layer worked out again on the page is the package's own on the same positions.

FRAMES tracked frames of each match of MATCHES are taken at seeded random among those with a ball,
in play or not, and on each players are moved in every one of WAYS. The frame is the cache's as it
is: the page holds its positions, velocities and ball to the bit (`trackviz.viewer.moved`), and a
moved player stands where `whatif.move` writes him, in the cache's float32, which the page's
`Math.fround` matches, so what is compared is the port and not the transport. The layer runs in
Python on the moved frame (`trackviz.whatif.move`, `trackviz.layers.run`, each layer built as the
page builds it, `trackviz.viewer.layers.built`), and its port in node on the frame as the page
hands it, the inputs read off the real frame and the players where the move puts them
(`trackviz.viewer.moved.inputs`, docs/prototypes/viewer3d/ports_node.js). The two outputs are
compared type by type with the layer's tolerance (`trackviz.viewer.ports.tolerance`).

It fails on any output past its tolerance, on an output one side has and the other not, on a port
that throws, and on a layer with no port.

    python docs/prototypes/viewer3d/check_ports.py [LAYER ...] [--frames N] [--seed S]
    python docs/prototypes/viewer3d/check_ports.py pass_lines --at 766 779 785 790   # 1996435's
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from trackviz import layers, whatif
from trackviz.layers import Context, Marks, Output, Paths, PerFrame, PerPair, PerPlayer, Surface
from trackviz.scene import Scene
from trackviz.viewer import moved, ports
from trackviz.viewer.layers import built

HERE = Path(__file__).resolve().parent
NODE = HERE / "ports_node.js"
MATCHES = (1996435, 1925299)
FRAMES = 12
WAYS = ("nobody", "one player", "the carrier", "a defender close to the ball", "five at once",
        "a defence sent back", "one off the pitch", "two on one spot")


def page_order(ctx: Context) -> list[int]:
    """The frame's players in the page's order: home then away, each by shirt number
    (`trackviz.viewer.data.tracking`)."""
    roster = ctx.match.roster.set_index("player_id")
    return sorted(ctx.players["player_id"].astype(int),
                  key=lambda p: (roster.team[p] != "home", int(roster.jersey_number[p])))


def moves(way: str, rng: np.random.Generator, ctx: Context) -> dict[int, tuple[float, float]]:
    """Who is moved in `way` and where to, by player_id, in metres."""
    p = ctx.players.reset_index(drop=True)
    xy, ids = p[["x", "y"]].to_numpy(float), p["player_id"].astype(int).to_numpy()
    half = np.array([ctx.match.pitch_length, ctx.match.pitch_width]) / 2
    ball = np.array([ctx.frame["ball_x"], ctx.frame["ball_y"]], float)
    team = ctx.frame.get("ball_poss_team_id")
    side = ({tid: s for s, tid in ctx.match.team_ids.items()}.get(int(team))
            if pd.notna(team) else None)
    off = np.flatnonzero(p["team"].to_numpy() != side) if side else np.arange(len(p))
    carrier = ctx.frame.get("ball_poss_player_id")

    def nudge(k: int, reach: float) -> tuple[float, float]:
        return tuple(np.clip(xy[k] + rng.uniform(-reach, reach, 2), -half - 2, half + 2))

    if way == "one player":
        k = rng.integers(len(p))
        return {int(ids[k]): nudge(k, 12)}
    if way == "the carrier" and pd.notna(carrier) and int(carrier) in ids:
        k = int(np.flatnonzero(ids == int(carrier))[0])
        return {int(ids[k]): nudge(k, 8)}
    if way == "a defender close to the ball":
        k = off[np.argmin(np.hypot(*(xy[off] - ball).T))]
        return {int(ids[k]): nudge(k, 6)}
    if way == "five at once":
        return {int(ids[k]): nudge(k, 10) for k in rng.choice(len(p), 5, replace=False)}
    if way == "a defence sent back":
        s = rng.choice([-1, 1])
        return {int(ids[k]): (float(np.clip(xy[k, 0] + s * rng.uniform(10, 30), -half[0],
                                            half[0])), float(xy[k, 1])) for k in off}
    if way == "one off the pitch":
        k = rng.integers(len(p))
        return {int(ids[k]): (float(rng.choice([-1, 1]) * (half[0] + 2)),
                              float(rng.uniform(-half[1], half[1])))}
    if way == "two on one spot":
        a, b = rng.choice(len(p), 2, replace=False)
        return {int(ids[b]): tuple(xy[a])}
    k = rng.integers(len(p))
    return {int(ids[k]): tuple(xy[k])}


def neutral(outputs: Sequence[Output], order: Sequence[int]) -> list[dict]:
    """A layer's outputs on a frame as a port returns them, players by their slot in `order`
    (`trackviz.viewer.ports`, "What a port returns")."""
    slot = {int(p): i for i, p in enumerate(order)}
    out = []
    for o in outputs:
        head = {"type": type(o).__name__, "heading": o.heading, "style": o.style}
        if isinstance(o, Surface):
            x, y = np.asarray(o.x, float), np.asarray(o.y, float)
            grids = {n: None if getattr(o, n) is None else np.asarray(getattr(o, n), float)
                     for n in ("values", "size", "shade")}
            if len(x) > 1 and x[1] < x[0]:
                x, grids = x[::-1], {n: g if g is None else g[:, ::-1] for n, g in grids.items()}
            if len(y) > 1 and y[1] < y[0]:
                y, grids = y[::-1], {n: g if g is None else g[::-1] for n, g in grids.items()}
            out.append(head | {"x": x.tolist(), "y": y.tolist(), "vmax": o.vmax,
                               **{n: None if g is None else g.ravel().tolist()
                                  for n, g in grids.items()}})
        elif isinstance(o, PerPlayer):
            v = o.values[o.values.index.isin(slot)].dropna()
            out.append(head | {"vmax": o.vmax, "values": [[slot[int(p)], _plain(x)]
                                                          for p, x in v.items()]})
        elif isinstance(o, PerPair):
            df = o.pairs[o.pairs["from_id"].isin(slot) & o.pairs["to_id"].isin(slot)]
            out.append(head | {"pairs": [
                [slot[int(r["from_id"])], slot[int(r["to_id"])], _plain(r["value"]),
                 _plain(r.get("strength", np.nan)), r.get("edge") if isinstance(
                     r.get("edge"), str) else None] for r in df.to_dict("records")]})
        elif isinstance(o, Marks):
            out.append(head | {"marks": [
                [m.kind, np.asarray(m.xy, float)[:, :2].tolist(), m.text, m.team, m.glyph]
                for m in o.marks]})
        elif isinstance(o, PerFrame):
            out.append(head | {"value": _plain(o.value), "vmax": o.vmax})
        elif isinstance(o, Paths):
            pts = o.points[o.points["player_id"].isin(slot)]
            out.append(head | {"points": [
                [slot[int(r["player_id"])], int(r["frame_id"]), float(r["x"]), float(r["y"])]
                for r in pts.to_dict("records")]})
    return out


def _plain(v: object) -> object:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return v


def _unspecial(v: object) -> object:
    """ports_node.js's strings for NaN and the infinities read back as numbers."""
    special = {"__NaN__": np.nan, "__Inf__": np.inf, "__-Inf__": -np.inf}
    if isinstance(v, list):
        return [_unspecial(x) for x in v]
    if isinstance(v, dict):
        return {k: _unspecial(x) for k, x in v.items()}
    return special.get(v, v) if isinstance(v, str) else v


def node(calls: list[dict]) -> list:
    """The ports run in node on `calls`, each {"name", "frame", "static"}."""
    files = [str(f) for f in ports.files()]
    run = subprocess.run(["node", str(NODE)], input=json.dumps({"files": files, "calls": calls}),
                         capture_output=True, text=True, check=True)
    return _unspecial(json.loads(run.stdout))


def compare(name: str, ref: list[dict], got: list[dict] | dict, tol: Mapping[str, float]
            ) -> list[str]:
    """What sets a port's outputs apart from the layer's beyond `tol`, in words; [] when none
    does. `tol` holds an absolute tolerance per quantity: "value", "xy", "strength"."""
    if isinstance(got, dict) and "error" in got:
        return [f"{name}: the port threw: {got['error'].splitlines()[0]}"]
    if len(ref) != len(got):
        return [f"{name}: {len(ref)} outputs in Python and {len(got)} in the port"]
    found = []
    for k, (a, b) in enumerate(zip(ref, got)):
        where = f"{name}[{k}] {a['type']}"
        if (a["type"], a["heading"], a["style"]) != (b.get("type"), b.get("heading"),
                                                     b.get("style")):
            found.append(f"{where}: type, heading or style {b.get('type')!r}, "
                         f"{b.get('heading')!r}, {b.get('style')!r}")
            continue
        found += _differs(where, a, b, tol)
    return found


def _close(a: object, b: object, t: float) -> bool:
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= t


def _differs(where: str, a: dict, b: dict, tol: Mapping[str, float]) -> list[str]:
    """One output's differences by its type."""
    v, xy = tol.get("value", 1e-9), tol.get("xy", 1e-9)
    if a["type"] == "Surface":
        out = []
        for n in ("x", "y"):
            if len(a[n]) != len(b[n]) or not np.allclose(a[n], b[n], atol=1e-9):
                return [f"{where}: its grid's {n} differs"]
        for n in ("values", "size", "shade"):
            if (a[n] is None) != (b.get(n) is None):
                out.append(f"{where}: {n} in one and not the other")
            elif a[n] is not None:
                p, q = np.asarray(a[n], float), np.asarray(b[n], float)
                if p.shape != q.shape or (np.isnan(p) != np.isnan(q)).any():
                    out.append(f"{where}: {n} has no value on different cells")
                    continue
                gap = np.nanmax(np.abs(p - q), initial=0.0)
                if gap > v:
                    out.append(f"{where}: {n} {gap:.3g} apart at most")
        if not _close(a["vmax"], b.get("vmax"), v):
            out.append(f"{where}: vmax {a['vmax']} against {b.get('vmax')}")
        return out
    if a["type"] == "PerPlayer":
        p, q = dict(map(tuple, a["values"])), dict(map(tuple, b["values"]))
        if set(p) != set(q):
            return [f"{where}: values for slots {sorted(set(p) ^ set(q))} on one side alone"]
        bad = [s for s in p if not _close(p[s], q[s], v)]
        out = [f"{where}: slots {bad} apart, as {[(p[s], q[s]) for s in bad][:3]}"] if bad else []
        return out + ([] if _close(a["vmax"], b.get("vmax"), v) else [f"{where}: vmax differs"])
    if a["type"] == "PerPair":
        # the lanes as a multiset: their order draws nothing, and a pair may come twice, from two
        # passers say; the sort is stable, so twins keep the order each side gave them
        p, q = (sorted(map(tuple, x), key=lambda r: (r[0], r[1])) for x in (a["pairs"], b["pairs"]))
        if [r[:2] for r in p] != [r[:2] for r in q]:
            return [f"{where}: pairs {sorted(set(r[:2] for r in p) ^ set(r[:2] for r in q))[:5]} "
                    f"on one side alone, or {len(p)} against {len(q)}"]
        bad = [r[:2] for r, s in zip(p, q) if not (_close(r[2], s[2], v) and r[4] == s[4]
                                                   and _close(r[3], s[3], tol.get("strength", v)))]
        return [f"{where}: pairs {bad[:5]} apart"] if bad else []
    if a["type"] == "Marks":
        if len(a["marks"]) != len(b["marks"]):
            return [f"{where}: {len(a['marks'])} marks in Python, {len(b['marks'])} in the port"]
        out = []
        for j, (m, n) in enumerate(zip(a["marks"], b["marks"])):
            same = (m[0], m[2], m[3], m[4]) == tuple(n[0:1] + n[2:5])
            p, q = np.asarray(m[1], float), np.asarray(n[1], float)
            if not same or not (_ring(p, q, xy) if m[0] == "polygon" else _line(p, q, xy)):
                out.append(f"{where}: mark {j} differs ({m[0]}, {len(m[1])} points)")
        return out
    if a["type"] == "PerFrame":
        return [] if _close(a["value"], b.get("value"), v) else [
            f"{where}: {a['value']} against {b.get('value')}"]
    p, q = np.asarray(a["points"], float), np.asarray(b["points"], float)
    if p.shape != q.shape or np.abs(p - q).max(initial=0.0) > xy:
        return [f"{where}: its points differ"]
    return []


def _line(p: np.ndarray, q: np.ndarray, t: float) -> bool:
    return p.shape == q.shape and np.abs(p - q).max(initial=0.0) <= t


def _ring(p: np.ndarray, q: np.ndarray, t: float) -> bool:
    """Two polygons alike up to the vertex their outline starts on: scipy's hull starts on a
    vertex of Qhull's choosing, which no port can follow."""
    return p.shape == q.shape and any(_line(p, np.roll(q, -k, axis=0), t) for k in range(len(q)))


def usable(scene: Scene) -> np.ndarray:
    """The match's tracked frames with a ball and players, as every frame of a window of the page
    has them (`trackviz.viewer.data.tracking`), the ball in play or not."""
    f = scene.frames
    with_players = np.unique(scene.players["frame_id"].to_numpy())
    return np.intersect1d(f.index[f["ball_x"].notna()].to_numpy(), with_players)


def frames_of(scene: Scene, rng: np.random.Generator, count: int) -> list[int]:
    """`count` of the match's usable frames at random."""
    ok = usable(scene)
    return sorted(int(k) for k in rng.choice(ok, min(count, len(ok)), replace=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="layers to check, every ported one by default")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--at", type=int, nargs="+", metavar="FRAME",
                        help="these tracked frames of the first match, a case a random draw "
                        "seldom meets, instead of FRAMES of each")
    args = parser.parse_args()
    names = args.names or sorted(n for n, cls in layers.available().items()
                                 if cls.recomputes and n in ports.PORTED)
    missing = [n for n in names if n not in ports.PORTED]
    rng, failures, seen = np.random.default_rng(args.seed), [], dict.fromkeys(names, 0)
    lays = dict(zip(names, built([n for n in names if n not in missing])))
    for mid in MATCHES[:1] if args.at else MATCHES:
        scene = Scene.load(mid)
        statics = {n: ports.static(lays[n], scene.match) for n in lays}
        picked = frames_of(scene, rng, args.frames)
        if args.at:
            # a frame with no ball or no players is in no window of the page: said, and left out
            picked = [f for f in args.at if f in set(usable(scene).tolist())]
            for f in sorted(set(args.at) - set(picked)):
                print(f"{mid} frame {f}: no ball or no players, in no window of the page, left out")
        for f in picked:
            base = scene.at(f)
            order = page_order(base)
            real = moved.inputs(base, order)
            for way in WAYS:
                ctx = whatif.move(base, moves(way, rng, base))
                frame = real | {"xy": moved.positions(ctx, order)}
                calls, refs = [], []
                for n, lay in lays.items():
                    refs.append(neutral(layers.run(lay, ctx), order))
                    calls.append({"name": n, "frame": frame, "static": statics[n]})
                for n, ref, got in zip(lays, refs, node(calls)):
                    found = compare(n, ref, got, ports.tolerance(n))
                    seen[n] += 1
                    failures += [f"{mid} frame {f}, {way}: {x}" for x in found]
        print(f"{mid}: {len(picked)} frames, {len(WAYS)} ways each", flush=True)
    for n in names:
        mine = [x for x in failures if f": {n}[" in x or f": {n}:" in x]
        print(f"  {'FAIL' if mine or n in missing else 'pass'}  {n}: {seen[n]} moved frames"
              + (", no port" if n in missing else f", {len(mine)} differing"))
    print("\n".join(failures[:40]))
    ok = not failures and not missing
    print(f"{'PASS' if ok else 'FAIL'}  {len(names)} layers, {len(failures)} differences")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
