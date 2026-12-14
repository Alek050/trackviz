"""Everything the package derives from the data, rebuilt by one command from whatever matches sit
under the data's `matches/`, so more data from the provider is a rerun and not a change of code:
the per-match cache, the formations, the location xG and the scale of the passing options' lanes,
the marking model and the floors of the marking and pressing lanes refitted on those matches, the
audits of the data and the tests that pin it, and the README's two figures.

Each stage is a process of its own that imports the package beside this file, with the data's root
in TRACKVIZ_DATA, under a memory cap where systemd can set one, SHARE of the memory available when
the command starts, and with as many workers as the stage's peak per worker fits under that cap,
never more than its units of work or the cores; the peaks were measured on the open data's largest
match. A stage that fails is counted and the next one runs; the summary at the end gives each
stage's exit code, time and workers, and the command exits 1 if any failed. The tests of the data
pin the release the package was built on, so with other data they fail where the data changed, which
the audits' fresh output shows. A refit that fails its own rule is not written, and its layer keeps
the fit it had (`trackviz.refits`). The body pose's tables rebuild themselves when their archive
changes (`trackviz.pose`).

    python rebuild.py                          # the data the package finds; audits into docs/
    python rebuild.py --root DIR --out DIR     # another root; audits and figures into DIR
    python rebuild.py --only cache formations
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS, CHECKS = HERE / "docs" / "data_specs", HERE / "docs" / "research" / "checks"
SHARE = 0.85            # the rest left to the system and to this process, set by eye


def recomputed(module: str, table: str, call: str) -> str:
    """Code for `python -c` that drops a table the package caches and serves while the files it
    read are unchanged, and computes it again: `module.call()`, cached as `table`."""
    return (f"from trackviz import {module}; from trackviz.config import cache_dir; "
            f"(cache_dir() / ('{table}_v%d.parquet' % {module}.VERSION)).unlink(missing_ok=True); "
            f"print('{table}:', {module}.{call}())")


@dataclass(frozen=True)
class Stage:
    """One step: its name, its arguments after the interpreter, where {jobs}, {derived}, {specs}
    and {figures} are filled in, its peak per worker in GiB (None for one process), and what its
    workers share out: matches, pose matches or the marking measure's fits."""

    name: str
    args: tuple[str, ...]
    gib: float | None = None
    per: str = "match"


# the peaks: a process's resident memory on the largest match, or the run's whole peak over its
# workers where they share it, rounded up
STAGES = (
    Stage("cache", ("-m", "trackviz.cache", "--jobs", "{jobs}"), 0.7),
    Stage("formations", ("-m", "trackviz.formations", "--jobs", "{jobs}"), 3.1),
    Stage("xg", ("-c", recomputed("xg", "xg_location", "fit"))),
    Stage("xthreat", ("-c", recomputed("passing_options", "xthreat_scale", "xthreat_scale"))),
    Stage("marking-extract", (str(CHECKS / "marking.py"), "--extract", "{derived}/marking",
                              "--jobs", "{jobs}"), 0.45),
    Stage("marking-fit", (str(CHECKS / "marking.py"), "--fit", "{derived}/marking", "--jobs",
                          "{jobs}"), 1.1, "fit"),
    Stage("marking-floor", (str(CHECKS / "lane_floors.py"), "marking", "--jobs", "{jobs}"), 0.5),
    Stage("pressing-floor", (str(CHECKS / "lane_floors.py"), "pressing", "--jobs", "{jobs}"), 1.0),
    Stage("measured", (str(SPECS / "audit_opendata.py"), "--jobs", "{jobs}", "--out", "{specs}"),
          0.95),
    Stage("measured-md", (str(SPECS / "render_measured.py"), "--out", "{specs}")),
    Stage("fields", (str(SPECS / "audit_fields.py"), "--jobs", "{jobs}", "--out", "{specs}"), 0.35),
    Stage("samples", (str(SPECS / "audit_samples.py"), "--jobs", "{jobs}", "--out", "{specs}"),
          0.65),
    Stage("orientation", (str(SPECS / "orientation_error.py"), "--jobs", "{jobs}", "--out",
                          "{specs}"), 0.75, "pose"),
    Stage("contract", ("-m", "pytest", str(HERE / "tests" / "test_data_contract.py"), "-q",
                       "-p", "no:cacheprovider")),
    Stage("figures", (str(CHECKS / "readme_figures.py"), "--out", "{figures}")),
)


def available_gib() -> float:
    """The memory available now, in GiB."""
    try:
        import psutil
    except ImportError:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    return psutil.virtual_memory().available / 2 ** 30


def capper() -> list[str] | None:
    """The prefix that runs a command in a systemd scope, where a memory cap can be set, or None
    where systemd cannot start one."""
    if shutil.which("systemd-run") is None:
        return None
    probe = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True)
    return ["systemd-run", "--user", "--scope", "-q"] if probe.returncode == 0 else None


def units(per: str, root: Path) -> int:
    """How many units of work a stage shares out among its workers."""
    from trackviz import pose
    from trackviz.io import skillcorner as sc
    n = len(sc.match_ids(root))
    # the marking measure: three starts and the control on every match, the model and the control
    # with each match held out, and each match's own fit
    return {"match": n, "pose": len(pose.matches(root)), "fit": 3 * n + 4}[per]


def workers(stage: Stage, cap_gib: float, root: Path) -> int:
    """As many workers as the stage's peak per worker fits under the cap, at most one a unit of
    work and one a core."""
    if stage.gib is None:
        return 1
    return max(1, min(units(stage.per, root), os.cpu_count() or 1, int(cap_gib // stage.gib)))


def run(stage: Stage, fill: dict, prefix: list[str] | None, cap_gib: float,
        env: dict) -> tuple[int, float]:
    """One stage, under the cap where there is a prefix to set it: its exit code and seconds."""
    argv = [sys.executable, *(a.format(**fill) for a in stage.args)]
    if prefix:
        argv = [*prefix, "-p", f"MemoryMax={int(cap_gib * 2 ** 30)}", "-p", "MemorySwapMax=0",
                *argv]
    t0 = time.perf_counter()
    code = subprocess.run(argv, cwd=HERE, env=env).returncode
    return code, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", help="the open-data directory; by default TRACKVIZ_DATA, else the "
                    "first data/ holding matches/ from here upwards or beside the package")
    ap.add_argument("--out", type=Path, help="a folder for the audits' files and the README's "
                    "figures, in place of docs/data_specs and docs/figures")
    ap.add_argument("--only", nargs="+", choices=[s.name for s in STAGES], metavar="STAGE",
                    help=f"run these stages alone: {', '.join(s.name for s in STAGES)}")
    a = ap.parse_args(argv)
    # this checkout's package, not the one the environment installs, here and in every stage
    sys.path.insert(0, str(HERE / "src"))
    from trackviz.config import cache_dir, data_dir
    root = data_dir(a.root).resolve()
    out = a.out.resolve() if a.out else None
    fill = {"derived": cache_dir(root), "specs": out / "data_specs" if out else SPECS,
            "figures": out / "figures" if out else HERE / "docs" / "figures"}
    for folder in fill.values():
        folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TRACKVIZ_DATA": str(root),
           "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE / "src"),
                                                       os.environ.get("PYTHONPATH")]))}
    prefix, cap = capper(), SHARE * available_gib()
    print(f"data {root}; " + (f"each stage under a cap of {cap:.1f} GiB" if prefix else
                              "no memory cap: systemd cannot start a scope here"))
    done = []
    for stage in (s for s in STAGES if not a.only or s.name in a.only):
        n = workers(stage, cap, root)
        print(f"── {stage.name}, {n} worker{'s' if n > 1 else ''} ──", flush=True)
        code, seconds = run(stage, fill | {"jobs": n}, prefix, cap, env)
        done.append((stage.name, code, seconds, n))
    print(f"\n{'stage':<16}{'exit':>5}{'seconds':>9}{'workers':>8}")
    for name, code, seconds, n in done:
        print(f"{name:<16}{code:>5}{seconds:>9.1f}{n:>8}")
    failed = [name for name, code, _, _ in done if code]
    print(f"{len(failed)} of {len(done)} stages failed" + (f": {', '.join(failed)}" if failed
                                                         else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
