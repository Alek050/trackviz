"""Where a window of a whole match spends its build, stage by stage: the build the GPU campaign
runs, `python -m trackviz.viewer MATCH --out OUT --windows N` (`trackviz.viewer.page.build`),
run as it is, with its stages timed from outside, so the code measured is the code the campaign
runs and writes the same binaries.

Each stage is a function of the package wrapped on its way in and out. A stage's own time is its
wall time less that of the stages it calls, which are counted under it, so the tree of stages
adds up to the build; the card is synchronised at every wrapper, so its work counts in the stage
that launched it. Per stage the report gives its calls, its own seconds and its total, the cores
it kept busy (the process's CPU time over its own wall time, every thread counted), the card's
mean utilisation over the `nvidia-smi` readings taken every SAMPLE_MS while it was on top, and
the process's largest resident memory then. Each window's stages are summed against the time the
build itself prints for that window, and what they leave is printed as unassigned. Cores and
memory are the build's own process's: the layers, which run in a process of their own beside the
fit, show only in the line the build prints for them.

    python docs/research/checks/window_profile.py build 1996435 OUT/match.html --windows 2 \
        --report OUT/profile.json
    python docs/research/checks/window_profile.py report OUT/profile.json

Its reports beside it read 1996435's first two windows: window_profile.txt the build as the package
has it, and window_profile.first.txt the build before the ball's fit read a body through its k-d
tree, flew its jacobian with its point and simulated the flight without numpy's per-call checks,
and before the layers ran beside the fit. Both builds write the same binaries to the byte.
"""
import argparse
import builtins
import functools
import importlib
import json
import re
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

SAMPLE_MS = 500
QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
# (module, attribute, label): a class's method is named "module.Class"
STAGES = [
    ("trackviz.viewer.page", "load", "load the match"),
    ("trackviz.viewer.page", "fit", "window data"),
    ("trackviz.viewer.page", "join", "join to the window before"),
    ("trackviz.viewer.page", "write_atomic", "write"),
    ("trackviz.viewer.page", "saved", "write"),
    ("trackviz.viewer.page", "write_page", "page"),
    ("trackviz.cache", "write", "write"),
    ("trackviz.viewer.pack", "encode", "pack the binary"),
    ("trackviz.viewer.layers", "window", "layers"),
    ("trackviz.viewer.layers", "key", "layers run"),
    ("trackviz.scene.Scene", "load", "scene load"),
    ("trackviz.viewer.data", "tracking", "tracking"),
    ("trackviz.viewer.data", "bodies", "pose rows"),
    ("trackviz.viewer.data", "lend", "strides lent"),
    ("trackviz.strides", "dress", "strides dress"),
    ("trackviz.viewer.data", "facing", "facing"),
    ("trackviz.viewer.data", "avatars", "bodies"),
    ("trackviz.viewer.data", "bodies_as_drawn", "bodies as drawn"),
    ("trackviz.viewer.data", "ball_as_drawn", "ball"),
    ("trackviz.viewer.data", "offside_layer", "offside"),
    ("trackviz.viewer.data", "event_rows", "events"),
    ("trackviz.viewer.data", "flights_data", "flights data"),
    ("trackviz.viewer.data", "match_data", "match data"),
    ("trackviz.avatar.Avatar", "fit", "fit"),
    ("trackviz.avatar.Avatar", "stance", "stance"),
    ("trackviz.avatar.Avatar", "motion", "motion"),
    ("trackviz.avatar.Avatar", "flight", "body flight"),
    ("trackviz.avatar.Avatar", "give_way", "give way"),
    ("trackviz.avatar.Avatar", "plant", "plant"),
    ("trackviz.avatar.Avatar", "ground", "ground"),
    ("trackviz.avatar.Avatar", "correctives", "correctives exact"),
    ("trackviz.avatar.Avatar", "coded", "correctives coded"),
    ("trackviz.avatar.Avatar", "skin", "skin"),
    ("trackviz.avatar", "quantize", "quantize"),
    ("trackviz.avatar", "principal", "correctives basis"),
    ("trackviz.ball", "fit", "flight fit"),
    ("trackviz.ball", "fly", "fly"),
    ("trackviz.ball", "against", "against"),
    ("trackviz.ball", "aside", "aside"),
    ("trackviz.ball", "strike", "strike"),
    ("trackviz.ball", "changes", "changes"),
    ("trackviz.ball", "contact", "contact"),
    ("trackviz.ball", "carry_touches", "carry touches"),
    ("trackviz.offside", "positions", "law 11"),
    ("trackviz.offside", "extents", "extents"),
    ("trackviz.timeline", "timeline", "timeline"),
]
WINDOW_LINE = re.compile(r"^window (\d+) of \d+: .*, ([\d.]+) s$")


class Profile:
    """The stages the build is in, and what each path of stages has taken in each window: the
    window is the build's count of `window_blob` calls, "before" until the first and "page" from
    the page's index on."""

    def __init__(self) -> None:
        import torch
        self.torch = torch
        self.stack: list[str] = []
        self.window: int | str = "before"
        self.mark = (time.perf_counter(), time.process_time())
        self.own = defaultdict(lambda: [0, 0.0, 0.0])        # calls, wall, cpu
        self.total = defaultdict(float)
        self.gpu = defaultdict(list)
        self.rss = defaultdict(int)
        self.card = defaultdict(int)
        self.unread = 0
        self.lines: list[str] = []

    def key(self) -> tuple:
        return (self.window, tuple(self.stack))

    def _sync(self) -> tuple[float, float]:
        if self.torch.cuda.is_initialized():
            self.torch.cuda.synchronize()
        return time.perf_counter(), time.process_time()

    def _close(self, now: tuple[float, float]) -> None:
        if self.stack:
            row = self.own[self.key()]
            row[1] += now[0] - self.mark[0]
            row[2] += now[1] - self.mark[1]
        self.mark = now

    def enter(self, label: str) -> float:
        now = self._sync()
        self._close(now)
        self.stack.append(label)
        self.own[self.key()][0] += 1
        return now[0]

    def leave(self, start: float) -> None:
        now = self._sync()
        self._close(now)
        self.total[self.key()] += now[0] - start
        self.stack.pop()

    def timed(self, fn: Callable, label: str, before: Callable[[], None] | None = None
              ) -> Callable:
        """`fn` timed as the stage `label`, with `before` run first, outside the stage."""
        @functools.wraps(fn)
        def run(*args, **kwargs):
            if before is not None:
                before()
            start = self.enter(label)
            try:
                return fn(*args, **kwargs)
            finally:
                self.leave(start)
        return run


def target(path: str) -> object:
    """The module, or the class inside one, a dotted name points to."""
    try:
        return importlib.import_module(path)
    except ModuleNotFoundError:
        module, name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module), name)


def install(p: Profile) -> None:
    """Every stage of STAGES wrapped, `window_blob` counting the windows, the page's index
    starting "page", the bodies' `points` timed as each window hands them to the ball, and the
    page module's prints kept for the windows' own times."""
    for path, name, label in STAGES:
        owner = target(path)
        setattr(owner, name, p.timed(getattr(owner, name), label))
    page = importlib.import_module("trackviz.viewer.page")
    data = importlib.import_module("trackviz.viewer.data")

    def next_window() -> None:
        p.window = 0 if p.window == "before" else int(p.window) + 1

    setattr(page, "window_blob", p.timed(page.window_blob, "window", next_window))
    setattr(page, "index", p.timed(page.index, "page index",
                                   lambda: setattr(p, "window", "page")))
    drawn = data.drawn_bodies

    def drawn_bodies(*args, **kwargs):
        b = drawn(*args, **kwargs)
        return b._replace(points=p.timed(b.points, "body points"))

    setattr(data, "drawn_bodies", p.timed(drawn_bodies, "drawn bodies"))

    def kept(*args, **kwargs):
        p.lines.append(" ".join(map(str, args)))
        builtins.print(*args, **kwargs)

    setattr(page, "print", kept)


def sample(p: Profile, stop: threading.Event) -> list[threading.Thread]:
    """The card's utilisation and memory from `nvidia-smi`, and the process's resident memory,
    every SAMPLE_MS, each put on the path of stages on top when it is read. One call a reading,
    since the tool's own loop can read "[Unknown Error]" from its second reading on; a reading
    that does not parse is counted and left out."""
    import psutil

    def card() -> None:
        while not stop.wait(SAMPLE_MS / 1000):
            out = subprocess.run(QUERY, capture_output=True, text=True).stdout
            try:
                util, used = (int(x) for x in out.split(","))
            except ValueError:
                p.unread += 1
                continue
            k = p.key()
            p.gpu[k].append(util)
            p.card[k[0]] = max(p.card[k[0]], used)

    def memory() -> None:
        me = psutil.Process()
        while not stop.wait(SAMPLE_MS / 1000):
            k = p.key()
            p.rss[k] = max(p.rss[k], me.memory_info().rss)

    threads = [threading.Thread(target=card, daemon=True), threading.Thread(target=memory,
                                                                           daemon=True)]
    for t in threads:
        t.start()
    return threads


def build(a: argparse.Namespace) -> None:
    import trackviz
    from trackviz.viewer import page
    print(f"trackviz from {trackviz.__file__}", flush=True)
    p = Profile()
    install(p)
    stop = threading.Event()
    threads = sample(p, stop)
    t0 = time.perf_counter()
    page.build(a.match, a.out, first=a.windows)
    wall = time.perf_counter() - t0
    stop.set()
    for t in threads:
        t.join(timeout=5)
    report = report_of(p, a.match, wall, trackviz.__file__)
    Path(a.report).write_text(json.dumps(report))
    show(report)


def report_of(p: Profile, match: int, wall: float, source: str) -> dict:
    """What `show` reads: every path of stages in every window, and each window's time as the
    build printed it."""
    printed = {str(int(m[1]) - 1): float(m[2]) for m in map(WINDOW_LINE.match, p.lines) if m}
    stages = [{"window": w, "path": list(path), "calls": c, "own_s": s, "own_cpu_s": cpu,
               "total_s": p.total[(w, path)], "gpu": p.gpu.get((w, path), []),
               "rss_max": p.rss.get((w, path), 0)}
              for (w, path), (c, s, cpu) in p.own.items()]
    return {"trackviz": source, "match": match, "wall_s": wall, "windows": printed,
            "card_peak_mib": {str(k): v for k, v in p.card.items()}, "card_unread": p.unread,
            "stages": stages}


def show(report: dict) -> None:
    """The report as a table a window: each path of stages under its parent, the heaviest first,
    and the window's unassigned share."""
    print(f"match {report['match']}, {report['wall_s']:.1f} s in all; "
          f"{report['card_unread']} readings of the card did not parse")
    by = defaultdict(list)
    for s in report["stages"]:
        by[str(s["window"])].append(s)
    order = ["before", *sorted((w for w in by if w.isdecimal()), key=int), "page"]
    for w in (w for w in order if w in by):
        rows = {tuple(s["path"]): s for s in by[w]}
        held = sum(s["own_s"] for s in rows.values())
        printed = report["windows"].get(w)
        name = f"window {int(w) + 1}" if w.isdecimal() else w
        card = report["card_peak_mib"].get(w, 0)
        print(f"\n{name}: its stages hold {held:.1f} s, the card at {card} MiB at most")
        if printed is not None:
            print(f"the build prints {printed:.1f} s for it: {printed - held:.1f} s, "
                  f"{(printed - held) / printed:.2%}, unassigned")
        print(f"{'stage':<44}{'calls':>8}{'own s':>9}{'total s':>9}{'cores':>7}"
              f"{'card %':>8}{'reads':>7}{'RSS GiB':>9}")

        def tree(parent: tuple, depth: int) -> None:
            kids = [k for k in rows if len(k) == len(parent) + 1 and k[:-1] == parent]
            for k in sorted(kids, key=lambda k: -rows[k]["total_s"]):
                s = rows[k]
                cores = s["own_cpu_s"] / s["own_s"] if s["own_s"] > 0 else 0.0
                gpu = s["gpu"]
                mean = f"{sum(gpu) / len(gpu):.0f}" if gpu else "-"
                print(f"{'  ' * depth + k[-1]:<44}{s['calls']:>8}{s['own_s']:>9.1f}"
                      f"{s['total_s']:>9.1f}{cores:>7.2f}{mean:>8}{len(gpu):>7}"
                      f"{s['rss_max'] / 2 ** 30:>9.2f}")
                tree(k, depth + 1)

        tree((), 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("match", type=int)
    b.add_argument("out", type=Path)
    b.add_argument("--windows", type=int, required=True)
    b.add_argument("--report", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("report", type=Path)
    a = ap.parse_args()
    if a.mode == "build":
        build(a)
    else:
        show(json.loads(a.report.read_text()))


if __name__ == "__main__":
    main()
