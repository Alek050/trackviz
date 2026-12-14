"""Body pose of the matches that have it: 29 joints per detected player, at 25 fps.

Pose and tracking are separate products on separate clocks. pose_frame_id = 2.5 * frame_id, the
tracking frame, so every fifth pose frame lands exactly on an even tracking frame and the rest fall
between two; `frame_id` names the tracking frame in every table, so a join never mixes clocks. Joint
x and y are pitch metres; z is exact relative to the player's centroid but not in the pitch frame,
so heights come from differences between joints and a body is anchored through its feet. Every
joint carries p90_mae_cm, the radius in cm that holds 90% of the provider's estimates. The clocks,
the coordinates and the error are from SkillCorner's data/bodypose/README.md.

The pose file is a product of its own, generated apart from the tracking. Its joints follow its own
player positions, not the tracking's, so a body sits apart from its tracked point and one drawn on
the tracking is moved onto it. It also lists players who are off the pitch at that moment, frozen
and never resolved but for a substitute about to come on, so rows with no joint at all are left
out here.

A match unzips to gigabytes of JSON. It is streamed through Arrow in batches that parse only the
joints asked for, so a read holds one batch at a time; the cached tables, which
`load_angles` and `load_joints` extract and keep in step with the archive, hold a whole match.
"""
from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pajson
from numpy.typing import ArrayLike

from . import cache, orientation
from .config import data_dir
from .io.skillcorner import FPS as TRACKING_FPS, Root

JOINTS = ("nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow",
          "rElbow", "lWrist", "rWrist", "lThumb", "rThumb", "lPinky", "rPinky", "midHip", "lHip",
          "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe",
          "lSmallToe", "rSmallToe")
ANGLE_JOINTS = ("nose", "lEar", "rEar", "lShoulder", "rShoulder", "lHip", "rHip")
POSE_FPS = 25.0
_JOINT = pa.struct([("xyz", pa.list_(pa.float64())), ("p90_mae_cm", pa.float64())])


def matches(root: Root = None) -> list[int]:
    """The matches with body pose: those the provider's MANIFEST.json lists, and any archive
    dropped into bodypose/raw/ since, so more pose data needs no change here."""
    folder = data_dir(root) / "bodypose"
    listed = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["matches"]
    dropped = (p.name.removesuffix(".jsonl.zip") for p in (folder / "raw").glob("*.jsonl.zip"))
    return sorted({int(m) for m in listed} | {int(m) for m in dropped})


def archive(match_id: int | str, root: Root = None) -> Path:
    """The zipped JSONL of one match, as downloaded from the provider."""
    return data_dir(root) / "bodypose" / "raw" / f"{match_id}.jsonl.zip"


def pose_frame(frame_id: ArrayLike) -> np.ndarray:
    """The pose frame at a tracking frame: 2.5 times it, a whole number on even tracking frames."""
    return np.asarray(frame_id, float) * (POSE_FPS / TRACKING_FPS)


def tracking_frame(pose_frame_id: ArrayLike) -> np.ndarray:
    """The tracking frame at a pose frame, fractional between two tracking frames."""
    return np.asarray(pose_frame_id, float) * (TRACKING_FPS / POSE_FPS)


def stream_joints(match_id: int | str, joints: tuple[str, ...] = ANGLE_JOINTS,
                  root: Root = None) -> Iterator[pd.DataFrame]:
    """Batches of one row per player per pose frame that has a period.

    Columns: pose_frame_id, period, player_id, and <joint>_x, _y, _z and _err for every joint
    asked for, NaN where the provider did not resolve that joint. A row where none of them was
    resolved is left out.
    """
    schema = pa.schema([
        ("frame", pa.int64()), ("period", pa.int64()),
        ("player_data", pa.list_(pa.struct([
            ("player_id", pa.int64()), ("joints", pa.struct([(j, _JOINT) for j in joints]))]))),
    ])
    options = pajson.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore")
    with zipfile.ZipFile(archive(match_id, root)) as zf, zf.open(f"{match_id}.jsonl") as fh:
        for batch in pajson.open_json(fh, parse_options=options):
            table = pa.Table.from_batches([batch])
            table = table.filter(pc.is_valid(table["period"]))
            listed = table["player_data"]
            flat, parent = pc.list_flatten(listed), pc.list_parent_indices(listed)
            found = pc.struct_field(flat, "joints")
            cols = {"pose_frame_id": pc.take(table["frame"], parent).to_numpy(),
                    "period": pc.take(table["period"], parent).to_numpy(),
                    "player_id": pc.struct_field(flat, "player_id").to_numpy()}
            for j in joints:
                joint = pc.struct_field(found, j)
                xyz = pc.struct_field(joint, "xyz")
                for k, axis in enumerate("xyz"):
                    cols[f"{j}_{axis}"] = pc.list_element(xyz, k).to_numpy()
                cols[f"{j}_err"] = pc.struct_field(joint, "p90_mae_cm").to_numpy()
            df = pd.DataFrame(cols)
            yield df[df[[f"{j}_x" for j in joints]].notna().any(axis=1)].reset_index(drop=True)


def angle_rows(joints: pd.DataFrame) -> pd.DataFrame:
    """The measurement for the rows of `stream_joints` that resolved every ANGLE_JOINT.

    Unsmoothed, since smoothing is a drawing choice. `frame_id`, the tracking frame, is null between
    tracking frames.
    """
    xy = [f"{joint}_{axis}" for joint in ANGLE_JOINTS for axis in "xy"]
    j = joints[joints[xy].notna().all(axis=1)]
    pose_frame_id = j["pose_frame_id"]
    frame = pd.Series(tracking_frame(pose_frame_id), index=j.index)
    return pd.concat([
        pd.DataFrame({"pose_frame_id": pose_frame_id,
                      "frame_id": frame.where(frame % 1 == 0).astype("Int64"),
                      "period": j["period"], "player_id": j["player_id"]}),
        orientation.from_pose(j, smooth=False).drop(columns="source"),
        j[["nose_err", "lShoulder_err", "rShoulder_err"]],
    ], axis=1).reset_index(drop=True)


def angles(match_id: int | str, root: Root = None) -> pd.DataFrame:
    """Every resolved player-frame of one match through `angle_rows`."""
    return pd.concat([angle_rows(b) for b in stream_joints(match_id, ANGLE_JOINTS, root)],
                     ignore_index=True)


def _sources(match_id: int | str, root: Root = None) -> dict[str, Path]:
    """The file a match's pose tables are read from."""
    return {"jsonl.zip": archive(match_id, root)}


def body_sources(match_id: int | str, root: Root = None) -> dict[str, Path]:
    """The files a match's bodies are built from, its tracking and its pose: what stamps the
    cached extents the offside layer reads (`trackviz.offside.extents`, `cache.fresh`)."""
    return {**cache._sources(match_id, root), **_sources(match_id, root)}


def load_angles(match_id: int | str, root: Root = None) -> pd.DataFrame:
    """The angle table of one match from the cache, extracted on first use and again whenever the
    archive changes (`cache.fresh`)."""
    target, files = cache.path("pose_angles", match_id, root), _sources(match_id, root)
    if not cache.fresh(target, files):
        source = cache.stamp(files)
        cache.write(angles(match_id, root), target, source)
    return pd.read_parquet(target)


def load_joints(match_id: int | str, root: Root = None) -> pd.DataFrame:
    """`stream_joints` of one match with all 29 JOINTS asked for, from the cache, extracted on
    first use and again whenever the archive changes; coordinates and uncertainties in float32, a
    thousand times finer than the provider's own error."""
    target, files = cache.path("pose_joints", match_id, root), _sources(match_id, root)
    if not cache.fresh(target, files):
        source = cache.stamp(files)
        parts = [b.astype({c: "float32" for c in b.columns if c.rsplit("_", 1)[-1] in
                           ("x", "y", "z", "err")}) for b in stream_joints(match_id, JOINTS, root)]
        cache.write(pd.concat(parts, ignore_index=True), target, source)
    return pd.read_parquet(target)
