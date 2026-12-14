# Sample sizes

Written by `audit_samples.py`; do not edit by hand. Counts of what the open data
holds.

*In play* is a frame with a period inside a phase of play. *Tracked* means it carries
players, which is all 22 and the ball, or it carries nothing. *Block* is the
out-of-possession phase type of that phase.

## By unit of analysis

| unit | n |
|---|---|
| matches | 20 |
| teams | 13 (1 to 7 matches each) |
| in-play frames | 633,035 |
| in-play frames that are tracked | 622,408 (98.3%) |
| frames covered by two phases at once | 6,767 |
| phases of play | 8,834 |
| `player_possession` events | 18,710 |
| `passing_option` events | 48,308 |
| `on_ball_engagement` events | 17,445 |
| `off_ball_run` events | 9,898 |
| passes (possessions ending in a pass) | 16,072 |
| shots (possessions ending in a shot) | 526 |
| offside passes (`pass_outcome == offside`) | 62 |

## Out-of-possession phases

Frames are tracked in-play frames.

| phase | phases | frames |
|---|---|---|
| `medium_block` | 2,880 | 244,911 |
| `low_block` | 1,623 | 139,066 |
| `high_block` | 1,196 | 99,831 |
| `chaotic` | 1,802 | 59,250 |
| `defending_set_play` | 360 | 24,589 |
| `defending_direct` | 677 | 22,679 |
| `defending_transition` | 185 | 22,157 |
| `defending_quick_break` | 111 | 9,925 |

## Per player

From `playing_time.total.minutes_played` in `match.json`.

| | |
|---|---|
| players appearing | 271 |
| matches per player | median 2, mean 2.3, max 7 |
| players in exactly one match | 101 |
| minutes per player | median 112 |
| players over 180 minutes | 105 |
| players over 270 minutes | 48 |

## Season aggregates

Season-level, filtered to performances above 60 minutes, one row per player, team and
position group. They describe a player's season, never a match.

| file | rows | players | player-team pairs | player, team and position group |
|---|---|---|---|---|
| `obr` | 407 | 284 | 285 | 407 |
| `passing` | 407 | 284 | 285 | 407 |
| `physical` | 406 | 268 | 271 | 406 |

Players appearing in the 20 matches with a physical row: 232 of 271 (85.6%).

## Passing-option layer

`xthreat`, `xpass_completion` and `passing_option_score` are SkillCorner model outputs,
defined on p. 68 of the specification.

| | |
|---|---|
| passing options | 48,308 |
| `xthreat` filled, worst match | 99.91% |
| `xpass_completion` filled, worst match | 99.91% |
| `passing_option_score` filled, worst match | 99.91% |
| options targeted by the pass | 31.4% |
| simultaneous options, median | 2 |
| options with a linked off-ball run | 20.4% |
| player possessions carrying options | 16,867 |
| of them with a targeted option | 15,161 |

All 20 matches ship the same 322 columns.

### By out-of-possession phase

| phase | options | targeted | mean xThreat | mean xPass | mean score | with run | mean defensive line height | organised defence |
|---|---|---|---|---|---|---|---|---|
| `medium_block` | 19,359 | 6,565 | 0.0042 | 0.887 | 0.825 | 17.8% | 35.88 | 75.2% |
| `low_block` | 12,732 | 3,762 | 0.0227 | 0.793 | 0.822 | 25.6% | 17.10 | 45.2% |
| `high_block` | 7,224 | 2,440 | 0.0008 | 0.864 | 0.800 | 15.5% | 48.90 | 66.2% |
| `chaotic` | 3,577 | 901 | 0.0079 | 0.719 | 0.798 | 12.8% | 37.12 | 21.5% |
| `defending_direct` | 1,780 | 480 | 0.0040 | 0.737 | 0.781 | 22.6% | 43.28 | 77.9% |
| `defending_transition` | 1,473 | 420 | 0.0295 | 0.738 | 0.823 | 45.2% | 39.30 | 15.3% |
| `defending_set_play` | 1,115 | 317 | 0.0254 | 0.737 | 0.777 | 19.7% | 10.74 | 9.1% |
| `defending_quick_break` | 834 | 210 | 0.0363 | 0.734 | 0.822 | 29.9% | 18.21 | 13.3% |
| `disruption` | 214 | 66 | 0.0022 | 0.711 | 0.783 | 13.6% | 59.45 | 1.4% |

### How the three option values relate

OLS of `passing_option_score` on `xthreat` and `xpass_completion`, 48,306 options: R² = 0.0687. Correlations: score with xThreat -0.0366, score with xPass 0.2469, xThreat with xPass -0.4638.

## Wyscout matching, on player possessions

Dynamic events are Wyscout events re-timed on the tracking; these flags say which parts
matched.

| flag | True | False | NaN |
|---|---|---|---|
| `is_player_possession_start_matched` | 97.6% | 2.4% | 0.0% |
| `is_player_possession_end_matched` | 97.1% | 2.9% | 0.0% |
| `is_previous_pass_matched` | 97.0% | 2.9% | 0.1% |
| `is_pass_reception_matched` | 82.1% | 1.7% | 16.2% |

## Possession end types

| `end_type` | possessions |
|---|---|
| `pass` | 16,072 |
| `possession_loss` | 1,475 |
| `shot` | 526 |
| `clearance` | 341 |
| `foul_suffered` | 222 |
| `unknown` | 74 |

## Events on the tracking

Every event is mirrored for its own team to attack +x (p. 11): `attacking_side` is the
direction the row's own team attacks in that period in 94,361 of 94,361 rows,
which for an on-ball engagement is the engaging team. Un-mirroring changes the sign of
both coordinates.

Where each event starts (`x_start`, `y_start`), un-mirrored, against its player in the
tracking at its `frame_start`:

| event | events | median | 90th pct | within 0.5 m |
|---|---|---|---|---|
| PP | 18,654 | 0.00 m | 0.34 m | 95.2% |
| PO | 48,275 | 0.00 m | 0.40 m | 92.7% |
| OBE | 17,431 | 0.02 m | 0.35 m | 94.4% |
| OBR | 9,889 | 0.02 m | 0.36 m | 94.2% |

Where each player possession ends (`x_end`, `y_end`), against the possessing player
in the tracking at its `frame_end`:

| distance | median | 90th pct | 99th pct | within 0.5 m |
|---|---|---|---|---|
| un-mirrored | 0.00 m | 0.34 m | 1.77 m | 95.0% |
| taken as they come | 8.79 m | 81.01 m | 106.73 m | 46.9% |

Over 18,667 possessions.

The provider's `last_defensive_line_x_end` against the last defender, the deepest
outfield opponent in the tracking at the same frame, over 18,668 possessions:
absolute difference median 0.00 m, 90th percentile 0.33 m.

## Provider attributes recomputed from the tracking

Each attribute recomputed from the tracking at its event's `frame_start`, in the row's
own frame, with the definition the specification writes down. Agreement is the share
of events where the recomputed value equals the provider's or, for a distance, lies
within 0.5 m of it.

| attribute | events | definition | page | compared | agreement | median gap |
|---|---|---|---|---|---|---|
| `inside_defensive_shape_start` | PP | inside the convex hull of all the opponents | 63 | 18,656 | 98.6% | — |
| `n_opponents_ahead_start` | PP | opponents ahead along x, goalkeeper excluded | 84 | 18,656 | 97.2% | — |
| `n_teammates_ahead_start` | PP | teammates ahead along x | 64 | 18,656 | 96.9% | — |
| `location_to_player_in_possession_start` | PO, OBR | ahead, same line or behind, at 3 m | 25 | 58,162 | 99.2% | — |
| `distance_to_player_in_possession_start` | PO, OBR | distance to the player in possession | 50 | 58,162 | 94.2% | 0.00 m |
| `separation_start` | PP, PO, OBR | distance to the closest opponent | 64 | 76,818 | 95.1% | 0.00 m |
| `interplayer_distance_start` | OBE | distance to the player targeted | 61 | 17,431 | 95.7% | 0.00 m |
| `goal_side_start` | OBE | closer than the player targeted to the centre of its own goal | 62 | 17,431 | 98.9% | — |
| `n_player_targeted_opponents_within_5m_start` | OBE | the target's opponents within 5 m | 64 | 17,431 | 96.8% | — |
| `last_defensive_line_x_start` | PP | x of the last defender, the deepest outfield opponent | 63 | 18,654 | 93.4% | 0.00 m |

## Offside positions in the tracking

A player is in an offside position by the tracked point when, in the opponents'
half, he is nearer their goal line than both the ball and the second-last
opponent. It is a position, not an offence: a referee calls the offence (Law 11).
Which team is judged, and on which frame, gives two counts of tracked frames:

| reading | frames | with a player in an offside position | players when there is one |
|---|---|---|---|
| the tracking's possession | 626,198 | 164,291 (26.2%) | 1.25 |
| the offside layer's | 591,224 | 156,881 (26.5%) | 1.26 |

The tracking's possession judges, on the frame itself, the team the tracking names in
possession of the ball, the player it puts on the ball aside. The layer judges, in play,
the team of the touch the frame follows, the player who played the ball aside, and reads
the frame as it stands or, from a pass, a shot or a free kick to the next touch, as the
play found it. A touch is the start of a player possession, the pass, shot or clearance
that ends one, or a free kick, all from the events; the ball going out of play ends the
moment, and a header or a dribble touch that the events do not hold is not one.
