"""Where the data lives on this machine. The package never hard-codes a path.

`data_dir()` resolves, in order: an explicit argument, the TRACKVIZ_DATA environment variable, and
otherwise the first `data` folder holding `matches/` found from the working directory upwards, then
the one beside the package's own source tree, which is the symlink this repo uses. A script run from
any folder of the repo therefore finds it. Underneath sits SkillCorner's open data as published
(`matches/<id>/`, `bodypose/`, `aggregates/`, `matches.json`), and the per-match parquet cache is
written to `<data>/derived`.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "TRACKVIZ_DATA"
_BESIDE_SOURCE = Path(__file__).resolve().parents[2] / "data"


def data_dir(path: str | os.PathLike | None = None) -> Path:
    """The open-data root. Fails fast, naming where it looked, when there is no `matches/` in it.

    A root given as an argument or through the environment is taken as meant: when it holds no
    `matches/` it fails at once instead of falling back to a folder found by searching.
    """
    chosen = path or os.environ.get(ENV_VAR)
    if chosen:
        root = Path(chosen).expanduser()
        if not (root / "matches").is_dir():
            raise FileNotFoundError(f"no SkillCorner open data under {root.resolve()}; "
                                    f"pass the path or set {ENV_VAR}")
        return root
    here = Path.cwd()
    for root in [d / "data" for d in (here, *here.parents)] + [_BESIDE_SOURCE]:
        if (root / "matches").is_dir():
            return root
    raise FileNotFoundError(f"no SkillCorner open data in a `data` folder from {here} upwards "
                            f"or at {_BESIDE_SOURCE}; pass the path or set {ENV_VAR}")


def cache_dir(path: str | os.PathLike | None = None) -> Path:
    """Where the per-match parquet cache lives, next to the data it was built from."""
    return data_dir(path) / "derived"
