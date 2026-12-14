"""The prototype's pages, as trackviz.viewer builds them: with --clip the clip's page,
klimala_goal.html, with every layer the page draws by output type and an annealing's search on
SUGGEST, and the JSON its checks read, data.json, from one fit; without, the whole match's,
match.html with its windows under match/. Each carries SkillCorner data and stays out of git. A
build runs with the machine free and under a memory cap.

    python docs/prototypes/viewer3d/build_match.py --clip          # the clip's page and data
    python docs/prototypes/viewer3d/build_match.py --clip --page   # the same data, page.html anew
    python docs/prototypes/viewer3d/build_match.py --first 2       # the first two windows
    python docs/prototypes/viewer3d/build_match.py                 # the whole match
    python docs/prototypes/viewer3d/build_match.py --check         # a window against a longer one
"""
import argparse

from extract_pose import F0, F1, HERE, MID, SUGGEST
from trackviz.viewer.__main__ import main


def build() -> None:
    """The arguments, then the viewer's command. It runs only when this file is the script: the
    build's layers run in a process of their own, which imports this file again as its main
    module (`trackviz.viewer.layers.start`), and a build started there too would run twice."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", action="store_true", help="the clip alone, inline, with its data")
    parser.add_argument("--first", type=int, help="build only the match's first windows")
    parser.add_argument("--check", action="store_true", help="a window against a longer build")
    parser.add_argument("--page", action="store_true", help="write the page again from the data "
                        "of the one on disk, after a change to page.html alone: nothing is fitted")
    parser.add_argument("--part", help="i/k: only the runs whose number is i modulo k, for k "
                        "processes at once; a later run with no --part writes the page")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        help="where the bodies are fitted; the GPU if there is one by default")
    args = parser.parse_args()
    page = HERE / ("klimala_goal.html" if args.clip else "match.html")
    if args.page:
        main(["--page", "--out", str(page)])
        return
    clip = ([str(F0), str(F1), "--data", str(HERE / "data.json"), "--suggest", str(SUGGEST)]
            if args.clip else [])
    main([str(MID), *clip, "--out", str(page),
          *(["--windows", str(args.first)] if args.first else []),
          *(["--part", args.part] if args.part else []), *(["--check"] if args.check else []),
          *(["--device", args.device] if args.device else [])])


if __name__ == "__main__":
    build()
