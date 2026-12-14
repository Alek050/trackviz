"""SkillCorner open data, read natively: tracking, match sheet, dynamic events and phases of play.

kloppy reads this tracking too, but it keeps the team in possession and not the player, has no
reader for the dynamic events or the phases, and loads the whole file into Python objects before a
frame limit applies. Here the JSONL goes through Arrow's parser, keeping only the fields the
canonical tables need. What the reader has to get right, none of it derivable from the code:

  PLAYER ID  tracking `player_id` is the match sheet's `id`, not `trackable_object`. A join on the
             field named "trackable" returns zero rows without raising, so unknown ids raise here.
  FRAMES     frames without a period (pre-match, half-time, post-match video) are dropped. A frame
             with a period carries all 22 players and the ball, height included, or nothing at all,
             so no frame is ever half-drawn.
  CLOCK      `timestamp` is the match clock: the second half starts at 45:00.
  PITCH      its size varies by match and comes from each match sheet, never a constant.
  BOOLEANS   a CSV column of True and False arrives as bool when it has no blanks and as object
             otherwise; both CSV readers turn every such column into pandas' nullable boolean.
  MINUTES    the sheet's start_time and end_time are on the match clock, which restarts at 45:00,
             so a change at half-time lands on the wrong side of the first half's added time. The
             roster carries the sheet's own frames instead (`playing_time`), which every tracked
             player-frame falls inside: start_frame and end_frame, null for a player who never
             came on.

Event coordinates are mirrored for each row's own team, the engaging one on an on-ball engagement,
to attack +x; tracking coordinates are not, so an event placed on a frame is un-mirrored with its
`attacking_side` (`trackviz.events`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pajson

from ..config import data_dir
from . import FRAME_COLUMNS, PLAYER_COLUMNS, Match

Root = str | os.PathLike | None
FPS = 10.0

# Declared, the schema reads every match, which Arrow's own block-by-block inference does not, and
# skips every field no table uses: detection flags, camera corners.
_TRACKING = pa.schema([
    ("frame", pa.int64()), ("period", pa.int64()), ("timestamp", pa.string()),
    ("ball_data", pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64())])),
    ("possession", pa.struct([("player_id", pa.int64()), ("group", pa.string())])),
    ("player_data", pa.list_(pa.struct([("player_id", pa.int64()), ("x", pa.float64()),
                                        ("y", pa.float64())]))),
])
_SIDES = ["home", "away"]


def match_ids(root: Root = None) -> list[int]:
    """Every match in the open data, from the folders named by a match id."""
    return sorted(int(p.name) for p in (data_dir(root) / "matches").iterdir()
                  if p.is_dir() and p.name.isdecimal())


def match_file(match_id: int | str, suffix: str, root: Root = None) -> Path:
    """One of a match's files, by the suffix the provider gives it: `match.json`, and so on."""
    return data_dir(root) / "matches" / str(match_id) / f"{match_id}_{suffix}"


def read_match(match_id: int | str, root: Root = None) -> Match:
    """Pitch size, attacking sides, team ids and roster of one match."""
    sheet = json.loads(match_file(match_id, "match.json", root).read_text(encoding="utf-8"))
    team_ids = {side: int(sheet[f"{side}_team"]["id"]) for side in _SIDES}
    side_of = {team_id: side for side, team_id in team_ids.items()}
    roster = pd.DataFrame([{
        "player_id": p["id"], "team_id": p["team_id"], "team": side_of[p["team_id"]],
        "jersey_number": p["number"], "short_name": p["short_name"],
        "position": p["player_role"]["acronym"],
        "position_group": p["player_role"]["position_group"],
        **_on_pitch(p),
    } for p in sheet["players"]]).astype({"start_frame": "Int64", "end_frame": "Int64"})
    return Match(match_id=int(sheet["id"]), pitch_length=float(sheet["pitch_length"]),
                 pitch_width=float(sheet["pitch_width"]),
                 play_direction=tuple(sheet["home_team_side"]), team_ids=team_ids,
                 roster=roster, sheet=sheet)


def read_tracking(match_id: int | str, root: Root = None,
                  match: Match | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The canonical (frames, players) tables of one match, in float64 metres.

    Only frames with a period are kept. `match` saves re-reading the sheet when the caller has it.
    """
    match = match or read_match(match_id, root)
    table = pajson.read_json(
        match_file(match_id, "tracking_extrapolated.jsonl", root),
        parse_options=pajson.ParseOptions(explicit_schema=_TRACKING,
                                          unexpected_field_behavior="ignore"))
    table = table.filter(pc.is_valid(table["period"]))
    ball, poss = table["ball_data"], table["possession"]
    side = pc.struct_field(poss, "group").to_pandas().str.removesuffix(" team")
    frames = pd.DataFrame({
        "frame_id": table["frame"].to_numpy(),
        "period": table["period"].to_numpy(),
        "clock_s": pd.to_timedelta(table["timestamp"].to_pandas()).dt.total_seconds().to_numpy(),
        "ball_x": pc.struct_field(ball, "x").to_numpy(),
        "ball_y": pc.struct_field(ball, "y").to_numpy(),
        "ball_z": pc.struct_field(ball, "z").to_numpy(),
        "ball_poss_team_id": side.map(match.team_ids).astype("Int64"),
        "ball_poss_player_id": pc.struct_field(poss, "player_id").to_pandas().astype("Int64"),
    })

    listed = table["player_data"]
    flat, parent = pc.list_flatten(listed), pc.list_parent_indices(listed)
    players = pd.DataFrame({
        "frame_id": pc.take(table["frame"], parent).to_numpy(),
        "period": pc.take(table["period"], parent).to_numpy(),
        "player_id": pc.struct_field(flat, "player_id").to_numpy(),
        "x": pc.struct_field(flat, "x").to_numpy(),
        "y": pc.struct_field(flat, "y").to_numpy(),
    })
    team = players["player_id"].map(dict(zip(match.roster["player_id"], match.roster["team"])))
    if team.isna().any():
        unknown = sorted(players.loc[team.isna(), "player_id"].unique())
        raise ValueError(f"match {match_id}: tracking ids not on the match sheet: {unknown}")
    players["team"] = pd.Categorical(team, categories=_SIDES)
    return frames[list(FRAME_COLUMNS)], players[list(PLAYER_COLUMNS)]


def _on_pitch(player: dict) -> dict:
    """A player's first and last frame on the pitch, from the sheet; null if never on."""
    total = player["playing_time"]["total"] or {}          # None for a substitute never used
    return {"start_frame": total.get("start_frame"), "end_frame": total.get("end_frame")}


def _booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Every column that holds only True and False, blanks or not, as nullable boolean."""
    for c in df.select_dtypes(include=["bool", "object"]).columns:
        values = df[c].dropna()
        if len(values) and values.map(type).isin([bool]).all():
            df[c] = df[c].astype("boolean")
    return df


def read_events(match_id: int | str, columns: list[str] | None = None,
                root: Root = None) -> pd.DataFrame:
    """Dynamic events as delivered, booleans typed. `columns` selects at read time; a missing
    column raises."""
    return _booleans(pd.read_csv(match_file(match_id, "dynamic_events.csv", root), usecols=columns,
                                 low_memory=False))


def read_phases(match_id: int | str, columns: list[str] | None = None,
                root: Root = None) -> pd.DataFrame:
    """Phases of play as delivered, booleans typed, with the same column selection as
    `read_events`. Their coordinates are mirrored like the events' (`trackviz.phases`)."""
    return _booleans(pd.read_csv(match_file(match_id, "phases_of_play.csv", root), usecols=columns,
                                 low_memory=False))


def read_aggregates(kind: str, columns: list[str] | None = None,
                    root: Root = None) -> pd.DataFrame:
    """The season aggregates of one `kind`, "physical", "obr" or "passing", as delivered, from
    every file of that kind under `aggregates/`, whatever competition and season it names. A row
    is a player in a team and a position group, so a player can hold several: collapse before
    joining on the player."""
    files = sorted((data_dir(root) / "aggregates").glob(f"*_{kind}aggregates_*.csv"))
    if not files:
        raise FileNotFoundError(f"no {kind} aggregates under {data_dir(root) / 'aggregates'}")
    return pd.concat([pd.read_csv(f, usecols=columns) for f in files], ignore_index=True)
