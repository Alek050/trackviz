"""Provider readers: each returns the same two per-match tables and one match sheet, whatever the
source.

    frames    frame_id, period, clock_s, ball_x, ball_y, ball_z, ball_poss_team_id,
              ball_poss_player_id
    players   frame_id, period, player_id (the sheet's player id), team, x, y
    Match     pitch size, play direction per period, team ids and roster

Column names are the Common Data Format's (0.3.2), flattened with an underscore: `ball.x` becomes
`ball_x`, and a player listed under `teams.home` has `team` 'home'. CDF carries neither a match
clock nor the player in possession, so `clock_s` (seconds on the match clock) and
`ball_poss_player_id` extend it in its own style. Values stay the provider's where CDF enumerates
differently, so `period` is a number from 1 and ids are the provider's own, integers where they are
whole numbers; a CDF export translates them.

`ball_poss_team_id` is the tracking's own view, frame by frame; the dynamic events' view of
possession comes from the phases (`trackviz.phases.possession`), and the two part around a
contested ball.

Coordinates are metres from the centre spot, in the provider's own orientation: which way each team
attacks is per-period match metadata, never baked into the coordinates, whereas CDF has the home
team attack left to right all match. SkillCorner is read natively by `trackviz.io.skillcorner`, and
any tracking dataset kloppy reads by `trackviz.io.kloppy`, which needs the `kloppy` extra when it
is called.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FRAME_COLUMNS = ("frame_id", "period", "clock_s", "ball_x", "ball_y", "ball_z",
                 "ball_poss_team_id", "ball_poss_player_id")
PLAYER_COLUMNS = ("frame_id", "period", "player_id", "team", "x", "y")


@dataclass(frozen=True, eq=False)
class Match:
    """One match sheet: the fields the package reads, and the provider's whole sheet for the rest.

    Field names follow CDF's meta file, values the provider's. Hashed and compared by identity: the
    roster and the sheet are a DataFrame and a dict.

    pitch_length, pitch_width   metres
    play_direction              the home team's attacking direction, one entry per period:
                                'left_to_right' or 'right_to_left'
    team_ids                    {'home': id, 'away': id}
    roster                      player_id, team_id, team, jersey_number, short_name, position,
                                position_group, and start_frame and end_frame, the player's
                                first and last frame on the pitch, null for one never used
    """

    match_id: int
    pitch_length: float
    pitch_width: float
    play_direction: tuple[str, ...]
    team_ids: dict[str, int]
    roster: pd.DataFrame
    sheet: dict
