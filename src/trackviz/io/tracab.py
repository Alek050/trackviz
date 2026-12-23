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
  METADATA  the specification puts the frame rate, the halves' frames and the team ids in the
            Parquet file's key-value metadata (`metadata`), but delivered files can carry none.
            The match's metadata file, XML or JSON as databallpy reads it, holds them and the
            team and player names (`read_match_info`, found next to the skeletons by
            `find_match_info`).
"""
from __future__ import annotations

import json
import os
import pathlib
import xml.etree.ElementTree as ET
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


@dataclass(frozen=True)
class Player:
    """One player of a match's metadata file."""

    team: int                  # 1 home, 0 away
    jersey: int
    first_name: str
    last_name: str
    player_id: int | None
    start_frame: int | None    # first and last frames on the pitch, None when not given
    end_frame: int | None


@dataclass(frozen=True, eq=False)
class MatchInfo:
    """A match's metadata file (TRACAB's XML, as delivered in the Netherlands, or its JSON).

    periods     {period id: (first frame, last frame)}, periods that were not played left out
    teams       {1: name, 0: name}
    team_ids    {1: id, 0: id}
    pitch       (length, width) in metres
    """

    game_id: int | None
    fps: int | None
    pitch: tuple[float, float] | None
    periods: dict[int, tuple[int, int]]
    teams: dict[int, str]
    team_ids: dict[int, int]
    players: tuple[Player, ...]

    def name(self, team: int, jersey: int) -> str | None:
        """The last name of the player of `team` wearing `jersey`, None when not listed."""
        for p in self.players:
            if p.team == team and p.jersey == jersey:
                return p.last_name or p.first_name or None
        return None


def _int(text: object) -> int | None:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def read_match_info(path: Path) -> MatchInfo:
    """A TRACAB metadata file, XML or JSON, as databallpy reads them: the `match` element's
    attributes, its `period`s and the `HomeTeam` and `AwayTeam` with their `Player`s in XML; the
    flat GameID, FrameRate, Phase{i}StartFrame and HomeTeam and AwayTeam keys in JSON."""
    raw = pathlib.Path(path).read_bytes()
    if raw.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
        return _match_info_json(json.loads(raw.decode("utf-8-sig")))
    return _match_info_xml(ET.fromstring(raw))


def _match_info_xml(root: ET.Element) -> MatchInfo:
    match = root if root.tag == "match" else root.find(".//match")
    if match is None:
        raise ValueError("not a TRACAB metadata file: no <match> element")
    pitch = (match.get("fPitchXSizeMeters"), match.get("fPitchYSizeMeters"))
    periods = {}
    for p in root.iter("period"):
        pid, first, last = (_int(p.get(k)) for k in ("iId", "iStartFrame", "iEndFrame"))
        if pid is not None and first and last:
            periods[pid] = (first, last)
    teams, team_ids, players = {}, {}, []
    for code, tag in ((1, "HomeTeam"), (0, "AwayTeam")):
        team = root.find(f".//{tag}")
        if team is None:
            continue
        name = team.findtext("LongName") or team.findtext("ShortName")
        if name:
            teams[code] = name.strip()
        if _int(team.findtext("TeamId")) is not None:
            team_ids[code] = _int(team.findtext("TeamId"))
        for p in team.iter("Player"):
            fields = {e.tag: (e.text or "").strip() for e in p}
            jersey = _int(fields.get("JerseyNo"))
            if jersey is None:
                continue
            players.append(Player(code, jersey, fields.get("FirstName", ""),
                                  fields.get("LastName", ""), _int(fields.get("PlayerId")),
                                  _int(fields.get("StartFrameCount")),
                                  _int(fields.get("EndFrameCount"))))
    return MatchInfo(game_id=_int(match.get("iId")), fps=_int(match.get("iFrameRateFps")),
                     pitch=(float(pitch[0]), float(pitch[1])) if all(pitch) else None,
                     periods=periods, teams=teams, team_ids=team_ids, players=tuple(players))


def _match_info_json(meta: dict) -> MatchInfo:
    if "GameID" not in meta and "FrameRate" not in meta:
        raise ValueError("not a TRACAB metadata file: no GameID or FrameRate")
    periods = {}
    for i in range(1, 6):
        first, last = _int(meta.get(f"Phase{i}StartFrame")), _int(meta.get(f"Phase{i}EndFrame"))
        if first and last:
            periods[i] = (first, last)
    teams, team_ids, players = {}, {}, []
    for code, key in ((1, "HomeTeam"), (0, "AwayTeam")):
        team = meta.get(key) or {}
        if team.get("LongName") or team.get("ShortName"):
            teams[code] = (team.get("LongName") or team.get("ShortName")).strip()
        if _int(team.get("TeamID")) is not None:
            team_ids[code] = _int(team.get("TeamID"))
        for p in team.get("Players", []):
            jersey = _int(p.get("JerseyNo"))
            if jersey is not None:
                players.append(Player(code, jersey, p.get("FirstName") or "",
                                      p.get("LastName") or "", _int(p.get("PlayerID")),
                                      _int(p.get("StartFrameCount")),
                                      _int(p.get("EndFrameCount"))))
    long_, short = meta.get("PitchLongSide"), meta.get("PitchShortSide")
    return MatchInfo(game_id=_int(meta.get("GameID")), fps=_int(meta.get("FrameRate")),
                     pitch=(float(long_) / 100, float(short) / 100) if long_ and short else None,
                     periods=periods, teams=teams, team_ids=team_ids, players=tuple(players))


def find_match_info(parquet: Path) -> Path | None:
    """The metadata file next to a skeleton file: of the XML and JSON files in its folder that
    read as TRACAB metadata, the one whose name shares the longest start with the skeleton
    file's. None when there is none; ValueError when two tie."""
    parquet = pathlib.Path(parquet)
    found = []
    for f in sorted(parquet.parent.iterdir()):
        if f.suffix.lower() not in (".xml", ".json") or not f.is_file():
            continue
        try:
            read_match_info(f)
        except (ValueError, ET.ParseError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        shared = len(os.path.commonprefix([f.stem.lower(), parquet.stem.lower()]))
        found.append((shared, f))
    if not found:
        return None
    found.sort(key=lambda x: -x[0])
    if len(found) > 1 and found[0][0] == found[1][0]:
        raise ValueError(f"more than one metadata file next to {parquet.name}: "
                         f"{found[0][1].name}, {found[1][1].name}; name one")
    return found[0][1]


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
    if n == 0:
        return Skeletons(frame=frame, team=np.empty(0, np.int64), jersey=np.empty(0, np.int64),
                         points=np.empty((0, 0, len(PARTS), 3), np.float32),
                         ball=np.empty((0, 3), np.float32), fps=None)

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
