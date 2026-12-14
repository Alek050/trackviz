"""Any tracking dataset kloppy reads, as the canonical tables, so the layers drawn from positions
draw for every provider kloppy covers.

A kloppy `TrackingDataset` carries, frame by frame, the ball as a point, the team in possession
and each player's position, and in its metadata the teams, the pitch, the periods and the
orientation. `tables` turns it into the frames and players tables and the match sheet of
`trackviz.io`. What it has to get right:

  COORDINATES  metres from the centre spot with y upwards, which is kloppy's SkillCorner
               coordinate system: any other is transformed to it with the pitch size the dataset
               carries, and one that carries none is refused
  ORIENTATION  the dataset's own where it holds for a whole period (kloppy's HOME_AWAY, AWAY_HOME
               and the two static ones), read into the sheet's play_direction; one that turns
               with the ball is transformed to the home team attacking left to right all match
  CLOCK        kloppy's timestamp runs from each period's start, so the match clock adds the
               period's kick-off (KICK_OFF_S): 45:00 for the second half
  IDS          the provider's as kloppy gives them, as integers where every one is a whole
               number, which SkillCorner's are
  POSSESSION   the team, where the provider gives it; kloppy keeps no player in possession, so
               ball_poss_player_id is empty
  ROSTER       a player's first and last frame are those of the tracking itself, his short name
               his last name, and his position kloppy's code for where he started, which names
               the goalkeeper GK as the package reads it

A dataset carries no dynamic events, no phases of play and no kits. `scene` therefore gives a
`trackviz.scene.Scene` with none of the first two, for the layers drawn from positions: the
movement, the Voronoi regions, pitch control, and the ones that take the team to read as a keyword.
A layer of SkillCorner's events or phases has nothing to read in it, and a figure has no score to
show. The kits are the ones given, else the package's default pair (`trackviz.kitcolours.defaults`).

kloppy is imported when a function is called, so this module imports without the `kloppy` extra.
A dataset loaded in its provider's own coordinates saves the transform, which kloppy makes point
by point. kloppy's SkillCorner reader holds a whole match as Python objects; that provider's files
are read natively by `trackviz.io.skillcorner`, against which the tests match this reader's tables.

    from kloppy import skillcorner
    ds = skillcorner.load(meta_data="1_match.json", raw_data="1_tracking_extrapolated.jsonl",
                          coordinates="skillcorner")
    match, frames, players = tables(ds)
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..kinematics import with_velocities
from . import FRAME_COLUMNS, PLAYER_COLUMNS, Match

if TYPE_CHECKING:
    from kloppy.domain import TrackingDataset

    from ..scene import Scene

# the match clock at each period's kick-off, in seconds: the two halves, extra time's and the
# shoot-out, as kloppy's readers take them off a provider's clock
KICK_OFF_S = {1: 0.0, 2: 45 * 60.0, 3: 90 * 60.0, 4: 105 * 60.0, 5: 120 * 60.0}
SIDES = ("home", "away")
EVENT_COLUMNS = ("event_id", "event_type", "frame_start", "frame_end", "player_id")


def _ids(values: Iterable[str | int]) -> dict:
    """Each id to itself, as an integer where every one of them is a whole number and no two of
    them the same one, as "7" and "07" would be."""
    values = list(values)
    whole = all(str(v).isdecimal() for v in values)
    whole = whole and len({int(v) for v in values}) == len(set(values))
    return {v: int(v) if whole else v for v in values}


def tables(dataset: TrackingDataset, match_id: int | str | None = None,
           kits: Mapping[str, Mapping[str, str]] | None = None
           ) -> tuple[Match, pd.DataFrame, pd.DataFrame]:
    """The canonical (match, frames, players) of a kloppy tracking dataset, in float64 metres.

    match_id  the match's id, the dataset's own `game_id` when None
    kits      {"home": {"jersey_color": "#rrggbb", "number_color": "#rrggbb"}, "away": {...}},
              which the sheet then carries as SkillCorner's does; with None a figure takes the
              package's default pair
    """
    from kloppy.domain import AttackingDirection, Orientation, Provider
    from kloppy.exceptions import OrientationError

    if dataset.metadata.orientation in (Orientation.BALL_OWNING_TEAM,
                                        Orientation.ACTION_EXECUTING_TEAM):
        dataset = dataset.transform(to_orientation=Orientation.STATIC_HOME_AWAY)
    # kloppy transforms point by point, seconds a match: a dataset already in these metres skips it
    if getattr(dataset.metadata.coordinate_system, "provider", None) != Provider.SKILLCORNER:
        dataset = dataset.transform(to_coordinate_system=Provider.SKILLCORNER)
    meta = dataset.metadata
    length, width = meta.pitch_dimensions.pitch_length, meta.pitch_dimensions.pitch_width
    if length is None or width is None:
        raise ValueError("the dataset carries no pitch size in metres, which the tables need")
    game = meta.game_id if match_id is None else match_id
    if game is None:
        raise ValueError("the dataset names no match: give match_id")
    game = _ids([game])[game]
    teams = {str(t.ground): t for t in meta.teams if str(t.ground) in SIDES}
    team_id = _ids(t.team_id for t in teams.values())
    player_id = _ids(p.player_id for t in teams.values() for p in t.players)

    periods = {p.id for p in meta.periods}
    unknown = sorted(periods - set(KICK_OFF_S))
    if unknown:
        raise ValueError(f"no kick-off time for period {unknown}: the match clock stops at a "
                         f"shoot-out, period {max(KICK_OFF_S)}")
    # one pass over the frames, a list per column
    who ={p: (player_id[p.player_id], s) for s, t in teams.items() for p in t.players}
    head, ball, owner, held, ids, side_of, xs, ys = [], [], [], [], [], [], [], []
    for f in dataset.records:
        b, on = f.ball_coordinates, f.ball_owning_team
        head.append((f.frame_id, f.period.id,
                     KICK_OFF_S[f.period.id] + f.timestamp.total_seconds()))
        ball.append((None,) * 3 if b is None else (b.x, b.y, getattr(b, "z", None)))
        owner.append(None if on is None else team_id[on.team_id])
        before = len(ids)
        for p, d in f.players_data.items():
            # kloppy's third ground is the referees': only the two teams' players are kept
            if d.coordinates is not None and p in who:
                ids.append(who[p][0])
                side_of.append(who[p][1])
                xs.append(d.coordinates.x)
                ys.append(d.coordinates.y)
        held.append(len(ids) - before)
    frame_id = np.array([h[0] for h in head], dtype=np.int64)
    if len(np.unique(frame_id)) != len(frame_id):
        raise ValueError("the dataset's frame ids repeat, and the tables index a match by them")
    period = np.array([h[1] for h in head], dtype=np.int64)
    ball = np.array(ball, dtype=float).reshape(-1, 3)
    whole = all(isinstance(v, int) for v in team_id.values())
    frames = pd.DataFrame({
        "frame_id": frame_id, "period": period, "clock_s": [h[2] for h in head],
        "ball_x": ball[:, 0], "ball_y": ball[:, 1], "ball_z": ball[:, 2],
        "ball_poss_team_id": pd.array(owner, dtype="Int64" if whole else object),
        "ball_poss_player_id": pd.array([pd.NA] * len(head), dtype="Int64"),
    })
    players = pd.DataFrame({
        "frame_id": np.repeat(frame_id, held), "period": np.repeat(period, held),
        "player_id": ids, "team": pd.Categorical(side_of, categories=list(SIDES)),
        "x": np.array(xs, dtype=float), "y": np.array(ys, dtype=float)})

    by_id = {p.id: p for p in meta.periods}
    if sorted(by_id) != list(range(1, len(by_id) + 1)):
        raise ValueError(f"the dataset's periods are {sorted(by_id)}, not 1 to {len(by_id)}")
    try:
        home = [AttackingDirection.from_orientation(meta.orientation, period=by_id[k])
                for k in sorted(by_id)]
    except OrientationError as e:
        raise ValueError("the dataset does not say which way each team attacks in each period: "
                         f"its orientation is {meta.orientation.name}") from e
    direction = tuple("left_to_right" if d == AttackingDirection.LTR else "right_to_left"
                      for d in home)
    seen = players.groupby("player_id")["frame_id"].agg(["min", "max"])
    roster = pd.DataFrame([{
        "player_id": player_id[p.player_id], "team_id": team_id[t.team_id], "team": s,
        "jersey_number": p.jersey_no, "short_name": p.last_name or p.name or str(p.player_id),
        "position": getattr(p.starting_position, "code", None),
        "position_group": (str(p.starting_position.parent)
                           if getattr(p.starting_position, "parent", None) else None),
        "start_frame": seen["min"].get(player_id[p.player_id]),
        "end_frame": seen["max"].get(player_id[p.player_id]),
    } for s, t in teams.items() for p in t.players]).astype({"start_frame": "Int64",
                                                              "end_frame": "Int64"})
    sheet = {"id": game, "provider": str(meta.provider),
             "date_time": meta.date.isoformat() if meta.date is not None else None,
             **{f"{s}_team": {"id": team_id[t.team_id], "name": t.name, "short_name": t.name}
                for s, t in teams.items()},
             **{f"{s}_team_kit": dict(k) for s, k in (kits or {}).items()}}
    match = Match(match_id=game, pitch_length=float(length),
                  pitch_width=float(width), play_direction=direction,
                  team_ids={s: team_id[t.team_id] for s, t in teams.items()}, roster=roster,
                  sheet=sheet)
    return match, frames[list(FRAME_COLUMNS)], players[list(PLAYER_COLUMNS)]


def scene(dataset: TrackingDataset, match_id: int | str | None = None,
          kits: Mapping[str, Mapping[str, str]] | None = None) -> Scene:
    """The dataset as a `trackviz.scene.Scene` that serves its frames to the layers: `tables`,
    the players with the velocities the cache derives at the dataset's frame rate
    (`trackviz.kinematics.with_velocities`), and no events, phases or timeline. A velocity is
    derived over frames one id apart, so a dataset whose ids skip, as one loaded at a fraction of
    its frames while its metadata keeps the full frame rate, is refused."""
    from ..scene import Scene
    match, frames, players = tables(dataset, match_id, kits)
    step = np.diff(frames["frame_id"].to_numpy())
    if len(step) and step.min() > 1:
        raise ValueError(f"the dataset's frame ids step by {step.min()}: a velocity needs every "
                         "frame, so load it at its full frame rate")
    players = with_velocities(players, float(dataset.metadata.frame_rate))
    empty = pd.DataFrame(columns=list(EVENT_COLUMNS))
    return Scene(match, frames.set_index("frame_id", drop=False),
                 players.sort_values("frame_id", kind="stable", ignore_index=True), empty,
                 pd.DataFrame())
