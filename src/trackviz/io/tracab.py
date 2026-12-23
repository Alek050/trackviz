"""TRACAB skeletal tracking (TF15, Parquet Skeleton External Format 1.1), read natively.

One row per frame; each frame holds a list of skeleton targets, each target a list of parts, each
part an id (`PARTS`) and a position. The reader keeps the frames asked for, flattens the nesting
with Arrow (no Python object per point), and returns dense arrays: one slot per person seen in the
window, a person being a (team, jersey) pair. What the reader has to get right, none of it
derivable from the code:

  UNITS     the specification says centimetres, but delivered files are in metres. Positions are
            read as metres and the reader raises when the median nose height is not that of a
            standing person, so a file in centimetres fails loudly instead of drawing 100x too big.
  TEAMS     1 is home, 0 away, 3 the officials (jersey 0 the referee, 1 and 2 the assistants);
            other team values are TRACAB's internal ones and are dropped, as is jersey -1
            (unassigned).
  PARTS     a target lists its parts in no fixed order: a part is placed by its id, never by its
            index in the list. Ids outside `PARTS` are unassigned and dropped.
  AXES      origin at the centre spot, x along the length, y across, z up. The axes are the
            stadium's: which way each team attacks is not in the file.
  METADATA  frame rate, the halves' first and last frames, the tracking area and the team ids sit
            in the Parquet file's key-value metadata (`metadata`), read without touching a row.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

Path = str | os.PathLike

# The 21 parts of skeleton format version 1, by id, in the order of the arrays the reader returns
PARTS = {1: "left_ear", 2: "nose", 3: "right_ear", 4: "left_shoulder", 5: "neck",
         6: "right_shoulder", 7: "left_elbow", 8: "right_elbow", 9: "left_wrist",
         10: "right_wrist", 11: "left_hip", 12: "pelvis", 13: "right_hip", 14: "left_knee",
         15: "right_knee", 16: "left_ankle", 17: "right_ankle", 18: "left_heel", 19: "left_toe",
         20: "right_heel", 21: "right_toe"}
PART_NAMES = tuple(PARTS.values())
TEAMS = {1: "home", 0: "away", 3: "officials"}
# A standing person's nose, in metres: anything else means the file is not in metres
_NOSE_HEIGHT = (1.0, 2.5)


@dataclass(frozen=True, eq=False)
class Skeletons:
    """A window of skeletal tracking.

    frame     (F,) TRACAB frame numbers, ascending
    team      (P,) team code per person (1 home, 0 away, 3 officials)
    jersey    (P,) jersey number per person
    points    (F, P, 21, 3) float32 metres, parts in `PART_NAMES` order, NaN where the person is
              not in the frame
    ball      (F, 3) float32 metres, NaN where the frame has no ball
    fps       the file's frame rate, None when its metadata does not say
    """

    frame: np.ndarray
    team: np.ndarray
    jersey: np.ndarray
    points: np.ndarray
    ball: np.ndarray
    fps: int | None


def metadata(path: Path) -> dict:
    """The file's key-value metadata, whole numbers as int, without reading a row."""
    raw = pq.read_metadata(path).metadata or {}
    out = {}
    for k, v in raw.items():
        key, value = k.decode(), v.decode()
        if key.startswith("ARROW:") or key == "pandas":
            continue
        try:
            out[key] = int(value)
        except ValueError:
            out[key] = value
    return out


def read_skeletons(path: Path, first: int | None = None, last: int | None = None,
                   teams: tuple[int, ...] = tuple(TEAMS)) -> Skeletons:
    """Frames `first` to `last` (TRACAB frame numbers, both included; the whole file when None) of
    the people in `teams`. Only those frames' row groups are decoded."""
    bounds = []
    if first is not None:
        bounds.append(("frame_number", ">=", first))
    if last is not None:
        bounds.append(("frame_number", "<=", last))
    table = pq.read_table(path, columns=["frame_number", "ball_exists", "ball", "skeletons"],
                          filters=bounds or None).sort_by("frame_number")
    frame = table["frame_number"].to_numpy().astype(np.int64)
    if len(np.unique(frame)) != len(frame):
        raise ValueError(f"{path}: frame numbers repeat")
    n = len(frame)

    ball = np.full((n, 3), np.nan, dtype=np.float32)
    has_ball = table["ball_exists"].to_numpy(zero_copy_only=False).astype(bool)
    b = table["ball"].combine_chunks()
    for i, axis in enumerate("xyz"):
        values = pc.struct_field(b, f"position_{axis}").to_numpy(zero_copy_only=False)
        ball[has_ball, i] = np.asarray(values, dtype=np.float32)[has_ball]

    targets = table["skeletons"].combine_chunks()
    row = pc.list_parent_indices(targets).to_numpy()
    flat = pc.list_flatten(targets)
    team = pc.struct_field(flat, "team").to_numpy(zero_copy_only=False).astype(np.int64)
    jersey = pc.struct_field(flat, "jersey_number").to_numpy(zero_copy_only=False).astype(np.int64)
    parts = pc.struct_field(flat, "parts")
    keep = np.isin(team, teams) & (jersey >= 0) & (jersey < 1000)

    # one slot per (team, jersey): home, away, officials, each by jersey
    rank = np.array([list(TEAMS).index(t) if t in TEAMS else len(TEAMS) for t in range(-1, 5)])
    key = np.where(keep, rank[np.clip(team, -1, 4) + 1] * 1000 + jersey, -1)
    keys, person = np.unique(key, return_inverse=True)
    person = person - (keys[0] == -1)           # the dropped targets' key, -1, sorts first
    person[~keep] = -1
    keys = keys[keys >= 0]
    people = np.stack([np.array(list(TEAMS))[keys // 1000], keys % 1000], axis=1)
    pairs = row[keep] * (len(keys) + 1) + person[keep]
    if len(np.unique(pairs)) != len(pairs):
        raise ValueError(f"{path}: a frame lists one (team, jersey) twice")

    target = pc.list_parent_indices(parts).to_numpy()
    point = pc.list_flatten(parts)
    part_id = pc.struct_field(point, "name").to_numpy(zero_copy_only=False).astype(np.int64)
    xyz = np.stack([np.asarray(pc.struct_field(point, f"position_{a}")
                               .to_numpy(zero_copy_only=False), dtype=np.float32)
                    for a in "xyz"], axis=1)
    lookup = np.full(max(PARTS) + 2, -1, dtype=np.int64)
    lookup[list(PARTS)] = np.arange(len(PARTS))
    part = lookup[np.where((part_id >= 0) & (part_id <= max(PARTS)), part_id, max(PARTS) + 1)]
    who = person[target]
    ok = (who >= 0) & (part >= 0)

    points = np.full((n, len(people), len(PARTS), 3), np.nan, dtype=np.float32)
    points[row[target[ok]], who[ok], part[ok]] = xyz[ok]

    nose = points[..., PART_NAMES.index("nose"), 2]
    if np.isfinite(nose).any():
        height = float(np.nanmedian(nose))
        if not _NOSE_HEIGHT[0] <= height <= _NOSE_HEIGHT[1]:
            raise ValueError(f"{path}: median nose height {height:.3g} is not a person's in "
                             "metres; is the file in centimetres?")
    fps = metadata(path).get("framerate")
    return Skeletons(frame=frame, team=people[:, 0].copy(), jersey=people[:, 1].copy(),
                     points=points, ball=ball, fps=fps if isinstance(fps, int) else None)


def schema() -> pa.Schema:
    """The format's schema, as the sample files carry it: for writing test files."""
    part = pa.struct([("name", pa.int32()), ("position_x", pa.float32()),
                      ("position_y", pa.float32()), ("position_z", pa.float32())])
    target = pa.struct([("jersey_number", pa.int32()), ("parts", pa.list_(part)),
                        ("parts_count", pa.int32()), ("team", pa.int32())])
    ball = pa.struct([(f"{k}_{a}", pa.float32()) for k in ("position", "velocity") for a in "xyz"])
    return pa.schema([("ball", ball), ("ball_exists", pa.bool_()),
                      ("frame_number", pa.int32()), ("skeleton_count", pa.int8()),
                      ("skeletons", pa.list_(target)), ("type", pa.int8()),
                      ("version", pa.int8())])
