"""Per-match parquet of the canonical tables: build once, load instantly.

The raw JSONL would otherwise be parsed again by every figure. `build` writes two files per match
under the data's `derived/` directory:

    frames_<id>_v<N>.parquet    the frames table
    players_<id>_v<N>.parquet   the players table, plus vx, vy and vel from kinematics, centred for
                                drawing, and the same three with a _causal suffix for models

The pose angles and joints of `trackviz.pose` live beside them, and in the matches with pose the
bodies' extents the offside layer reads (`trackviz.offside.extents`), which the 3D viewer's build of
a whole match writes (`trackviz.viewer.page`). Each table carries its own version in its name, in
VERSIONS: a table whose bytes change gets a new number. The cache cannot see a change of logic on
its own, so tests/test_cache.py pins a hash of the code that reads and derives each table: a change
there fails that test until the cache is rebuilt beside the old one, and the number moves when the
bytes do. `build` and `write` are outside that hash. Nor can it see a change of data, and the
provider re-publishes its files in place, under the same names, so each table keeps the size and
modification time of the files it was read from: `load` rebuilds it when they no longer match and
serves it when they are gone, and `trackviz.pose` keeps its tables by the same rule (`stamp`,
`fresh`). Coordinates and speeds are float32, which holds the files' centimetre resolution exactly,
and every write goes through a temporary file of its own, so an interrupted build leaves nothing
that `load` would read and two builds of one match never collide.

`build_all` parallelises by match, never inside one, with each worker's compute threads (BLAS,
OpenMP, Arrow) pinned to one. The parallel build writes the same bytes as the serial one, which the
tests assert.

Run: python -m trackviz.cache --jobs -1
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed, parallel_config

from .config import cache_dir
from .io import skillcorner as sc
from .io.skillcorner import Root
from .kinematics import with_velocities

VERSIONS = {"frames": 3, "players": 4, "pose_angles": 4, "pose_joints": 2, "bodies": 1}
_FLOAT32 = ("x", "y", "vx", "vy", "vel", "vx_causal", "vy_causal", "vel_causal", "ball_x", "ball_y",
            "ball_z")
_SOURCE = b"trackviz.source"


def path(table: str, match_id: int | str, root: Root = None) -> Path:
    """Where a cached table of one match lives."""
    return cache_dir(root) / f"{table}_{match_id}_v{VERSIONS[table]}.parquet"


def write(df: pd.DataFrame, target: Path, source: str | None = None) -> None:
    """Parquet through a temporary file of its own, so a crash never leaves a readable half and two
    writers never share one: the replace that follows is atomic on one filesystem, the old file or
    the new. `source` goes into the file's metadata, where `load` compares it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df.astype({c: "float32" for c in _FLOAT32 if c in df.columns}),
                                 preserve_index=False)
    if source is not None:
        table = table.replace_schema_metadata({**table.schema.metadata, _SOURCE: source.encode()})
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        pq.write_table(table, tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def stamp(files: dict[str, Path]) -> str:
    """Size and modification time of each file a table is read from, under a label of its own."""
    stats = {label: f.stat() for label, f in files.items()}
    return json.dumps({label: [s.st_size, s.st_mtime_ns] for label, s in stats.items()})


def fresh(target: Path, files: dict[str, Path]) -> bool:
    """Whether a cached table can be served: it exists, and the files it was read from are either
    unchanged since it was written or gone, which leaves nothing to rebuild it from."""
    if not target.exists():
        return False
    if not all(f.exists() for f in files.values()):
        return True
    return pq.read_schema(target).metadata.get(_SOURCE) == stamp(files).encode()


def _sources(match_id: int | str, root: Root = None) -> dict[str, Path]:
    """The files a match's frames and players are read from, by the suffix the provider gives."""
    return {s: sc.match_file(match_id, s, root) for s in ("match.json",
                                                          "tracking_extrapolated.jsonl")}


def build(match_id: int | str, root: Root = None) -> dict:
    """Read, derive and write both tables of one match. Returns what it wrote, for the log."""
    t0 = time.perf_counter()
    source = stamp(_sources(match_id, root))
    frames, players = sc.read_tracking(match_id, root)
    tables = {"frames": frames, "players": with_velocities(players, sc.FPS)}
    for name, df in tables.items():
        write(df, path(name, match_id, root), source)
    return {"match_id": int(match_id), "frames": len(frames), "player_rows": len(players),
            "mb": round(sum(path(n, match_id, root).stat().st_size for n in tables) / 1e6, 1),
            "seconds": round(time.perf_counter() - t0, 1)}


def build_all(match_ids: list[int] | None = None, jobs: int = 1, root: Root = None) -> pd.DataFrame:
    """Build every match, or the ones given, one match per worker."""
    ids = sc.match_ids(root) if match_ids is None else list(match_ids)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=jobs)(delayed(build)(m, root) for m in ids)
    return pd.DataFrame(rows)


def load(match_id: int | str, table: str = "players", columns: list[str] | None = None,
         root: Root = None) -> pd.DataFrame:
    """The cached `frames` or `players` table of one match, built on first use and rebuilt when the
    files it was read from have changed (`fresh`).

    `columns` is pushed into the parquet read, so only those columns leave the disk.
    """
    target = path(table, match_id, root)
    if not fresh(target, _sources(match_id, root)):
        build(match_id, root)
    return pd.read_parquet(target, columns=columns)


def main() -> None:
    """Build every match's cache and print what each one cost, for `python -m trackviz.cache`."""
    parser = argparse.ArgumentParser(description="Build the per-match parquet cache.")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--root", help="open-data directory; defaults to TRACKVIZ_DATA, then the "
                        "nearest data folder upwards, then the one beside the package")
    args = parser.parse_args()
    t0 = time.perf_counter()
    report = build_all(jobs=args.jobs, root=args.root)
    print(report.to_string(index=False))
    print(f"{len(report)} matches, {report.player_rows.sum():,} player rows, "
          f"{report.mb.sum():.0f} MB, {time.perf_counter() - t0:.1f} s with {args.jobs} jobs")


if __name__ == "__main__":
    main()
