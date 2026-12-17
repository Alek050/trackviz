"""The viewer's command: the 3D page of a window of a match, or of the whole match, built on the
graphics card where there is one (`trackviz.viewer.page.build`).

    python -m trackviz.viewer MATCH FIRST LAST --out page.html [--data window.json]
    python -m trackviz.viewer MATCH --out match.html [--windows N] [--part i/k] [--check]
    python -m trackviz.viewer --page --out page.html     # page.html and the ports anew, no fit

A window, FIRST to LAST in tracking frames, goes inline in one file, and `--data` writes the JSON
the viewer's checks read from the same fit. A whole match has its windows beside the page, in the
folder named after it.
"""
import argparse
from collections.abc import Sequence
from pathlib import Path

from .page import again, build


def main(argv: Sequence[str] | None = None) -> None:
    """The command's arguments, then the page."""
    p = argparse.ArgumentParser(prog="python -m trackviz.viewer",
                                description=__doc__.splitlines()[0])
    p.add_argument("match", nargs="?", type=int, help="the match's id")
    p.add_argument("first", nargs="?", type=int, help="the window's first tracking frame")
    p.add_argument("last", nargs="?", type=int, help="its last, both in one run of the 22")
    p.add_argument("--out", type=Path, required=True, help="the page to write")
    p.add_argument("--data", type=Path, help="a window's JSON for the checks, from the same fit")
    p.add_argument("--page", action="store_true", help="write the page at --out again from the "
                   "data it holds, its ports' inputs and constants made anew, after a change to "
                   "page.html or to a port: nothing is fitted")
    p.add_argument("--windows", type=int, help="build only the match's first windows")
    p.add_argument("--part", help="i/k: only the runs whose number is i modulo k, for k "
                   "processes at once; a later run with no --part writes the page")
    p.add_argument("--check", action="store_true", help="a window against a longer build")
    p.add_argument("--device", choices=("cuda", "cpu"),
                   help="where the bodies are fitted; the GPU if there is one by default")
    p.add_argument("--layers", nargs="*", help="the registered layers to draw by output type, "
                   "none with the flag alone; every one the page does not draw its own way when "
                   "left out")
    p.add_argument("--suggest", type=int, metavar="FRAME", help="an annealing's search on this "
                   "tracking frame, played step by step in the window that holds it")
    p.add_argument("--objective", default="danger", help="the search's objective "
                   "(trackviz.annealing.OBJECTIVES)")
    args = p.parse_args(argv)
    if args.page:
        again(args.out)
        return
    if args.match is None or (args.first is None) != (args.last is None):
        p.error("give a match, and a window's first and last frames or neither")
    window = None if args.first is None else (args.first, args.last)
    if args.data is not None and window is None:
        p.error("--data is a window's JSON: give its first and last frames")
    build(args.match, args.out, window, args.windows, args.part, args.device, args.data,
          args.check, args.layers, args.suggest, args.objective)


if __name__ == "__main__":
    main()
