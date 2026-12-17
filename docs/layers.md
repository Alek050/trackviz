# Layers: what the data can draw

Every layer the package can draw from the SkillCorner open data, where each value comes from, and
how it looks in a figure, a video and the 3D viewer. How full each field is lives in
`data_specs/fields.md`; page numbers cite SkillCorner's Dynamic Events CSV specification of
2025-02-16, and the twelve EPV columns and the eight pressure and difficulty bands are documented in
the upstream README at commit 4340d27 and defined in the provider's articles. Each layer's
validation card names the model behind it (`python -m trackviz.layers`).

**Every layer of one frame is a filter.** Each one below switches on or off frame by frame, in the
figure, the video and the 3D viewer alike, the maps over a span aside ("Event maps"), and at most
two or three combine, so the picture stays readable; when they do, one is drawn at full strength and
the others faded halfway to the background, a field with lanes, rings or lines and never two fields
(`architecture.md`, "The visual grammar"). A smoothed pitch control under the carrier's options
makes one pair; the offside line with a run about to start makes another. What matters in a frame is
for the coach or the scout to decide, not the package.

## One layer, three renderers

A layer is a function of the frame. At frame *t* it returns geometry in pitch metres (points,
segments, polygons, surfaces and labels, with a height where one exists), a style token and a
provenance tag: **measured** (tracking, pose), **provider model** (credited on the figure),
**derived** (computed here), **estimated** or **moved**. The figure draws it on the pitch, the video
draws it frame after frame, and the 3D viewer lays the same geometry on the turf or at its height.
No renderer computes anything, the 3D page's three checked ports aside (`architecture.md`, "The 3D
viewer"), so a parameter such as `layers=["possession", "options", "runs"]` means the same in all
three.

What that forces:

- **An event is valid from `frame_start` to `frame_end`**, and at frame *t* a layer shows the
  events active at *t*.
- **Events are un-mirrored before they touch the tracking**, each with its own `attacking_side`:
  both coordinates change sign for a team attacking right to left, and an on-ball engagement
  follows the engaging team.
- **Positions come from the tracking, values from the events.** An option's arrow ends at the
  receiver's tracked position at *t*; its xThreat is the provider's value at the passing moment
  and says so.
- **The provider's option values are stamps, not curves.** xThreat, xPass and the score are given
  once per option: at the pass if one was played, otherwise at the frame that maximises score ×
  xThreat × xPass while the score is above 0.6, which `peak_passing_option_frame` names (p. 10).
  Between `frame_start` and `frame_end` the layer shows that stamp and when it was taken.
- **A value that looks ahead is drawn as what happened next**, never as the state of frame *t*:
  `lead_to_shot` and `lead_to_goal` (10 s after the event, p. 44), the next phase (pp. 36-37),
  `break_defensive_line` (it reads to one second after the run, p. 83).
- **A field in a video is its model's, ten times a second.** Recomputed on every frame of the
  broadcast, the free spaces of Stein et al. 2018 (the region each player reaches first) flickered,
  and the two coaches who tested them found it irritating. The video runs each layer on the
  tracking's own frames, blends the frames between for display, holds a top the layer sets frame by
  frame at the clip's largest, and smooths a field in time only when asked, since none of the
  smoothings measured stops the fields that flicker most without drawing on a tracked frame a
  field the model does not give (`research/checks/video_flicker.py`; `architecture.md`, "Video").
- **The detection flags and the camera footprint are never drawn.**
- **Every drawn event carries its card.** Under the pointer, a lane, a run, an engagement or a pass
  on the timeline shows what the provider records of it, in a coach's words, and the panel's players
  tab holds the possession on now.

## Every frame: tracking and match sheet

| layer | fields | 2D and video | 3D |
|---|---|---|---|
| players | `player_data[]` x, y; team from the sheet | dots in the kit colour (`jersey_color`), shirt number (`players[].number`) in `number_color` | avatars in the pose matches, tokens elsewhere |
| labels | `short_name`, `player_role.acronym` | the short name under the token, for every player or the ones asked for, haloed in the pitch's colour | billboards |
| ball | `ball_data` x, y, z | the ball with a shadow offset by its height, which alone shows it by default; asked (`ball_height=True`), the height written above 1.8 m, SkillCorner's high-pass threshold (p. 43) | between two touches one flight a football can make, fitted to the tracking, and at each touch against the boot that strikes it (`trackviz.ball`) |
| ball carrier | the player of the provider's player possession under way, first touch to last; the tracking's own `possession.player_id` names the other side around a contested ball, as in the goal of 1996435 from frame 28183, and covers fewer frames (`research/checks/carrier_sources.py` counts how often the two name the same player) | a ring on the carrier, keyed "On the ball" in the legend | the same ring |
| movement | the tracking over the last seconds, and the velocity at the frame from `trackviz.kinematics` (`trackviz.movement`) | each player's last 3 s as the viewer's comet in the shirt's colour, its profile ending where the path meets the token; the velocity as an arrow to where 1 s at it takes the player, for everyone, no one or the players named (`arrows=`), the trails kept for all; what the player did next as a faded comet when asked; every element a keyword | the same on the turf |
| pitch control | the players' positions and causal velocities and the ball, through databallpy's Fernández & Bornn, read the right way round (`trackviz.pitch_control`) | a field from one team's shirt to the other's at one lightness, its opacity rising with the lead so where no team leads the pitch shows through; the legend says control and the caption names the model | on the turf |
| dominant regions | the players' positions, each spot to the nearest player (mplsoccer's Voronoi, `trackviz.dominant_regions`) | each player's cell, filled light in his team's shirt and edged | the same on the turf |
| accessible space | the players' positions and causal velocities and the ball, through accessible-space's fan of simulated passes and runs (Bischofberger & Baca 2026, `trackviz.accessible_space`); weighed spot by spot by an xG, the package's location xG or any its user gives, it is the dangerous space | the space within reach as a field in green, the colour of what is safe, its opacity rising with the chance the team gets there first; the dangerous space in red, the colour of danger, at full strength at its 99th percentile; the caption names the model | on the turf |
| cover shadow | the dangerous and the total space the attackers gain when each defender leaves the pitch, in square metres (accessible-space's `get_das_covered`) | a ring in the neutral ink round each defender, from 0.06 to 0.45 m wide with his share of the largest shadow and none at 0 or below; both shadows off the pitch, in a table beside it, a row per defender keyed by his token, its columns, rows, order and bold each a keyword | rings round the defenders |
| OBSO | the chance the team on the ball scores with its next touch, spot by spot (Spearman 2018, `trackviz.obso`): databallpy's control without the attackers in an offside position, where the next touch happens, and an xG its user gives | a field in red, the colour of danger, at full strength at its 99th percentile; without an xG nothing is drawn and the title says so | on the turf |
| marking | each defender's chance of marking each attacker, Franks et al.'s hidden Markov model fitted on these matches' organised blocks (`trackviz.marking`), certain over the stretch of the block, or up to the frame with `causal` | a lane in the neutral ink from each defender to the attacker he marks, as wide and as solid as its certainty, from 10% up; a row per lane in a table beside the pitch, keyed by the attacker, how certain and who marks him by number, so an attacker two defenders may mark takes two rows; nothing outside an organised defence, and the title says so | lanes on the turf |
| Pressing Intensity | each defender's chance of reaching each attacker within 1.5 s, the ball merged into the carrier, through unravelsports' functions with the paper's roles (`trackviz.pressing`) | a lane in red, the colour of pressure, from each defender to each attacker he reaches with 5% or more, as wide and as solid as the chance; a ring on each attacker under 5% or more of pressure, the chance at least one defender reaches him, its figures in a table beside the pitch | lanes and rings on the turf |
| the player's vision | Bekkers' field of view with what the others hide (`trackviz.player_view` on `trackviz.vision`), for the player asked for, else the carrier, else the player nearest the ball: the head measured from the pose in the two pose matches, else the direction of his run held 3 s, and toward the ball for one who has not moved | the field in the blue of what a model points at without taking a side, ending where his field of view ends, its opacity what he can see from a floor of 30% up, so what he sees little of still reads apart from what he does not see; what the others hide cut out of it, the pitch showing through as in the model's own figures, or by keyword in the red of what is bad, in a grey or in a colour of one's own, then keyed "Hidden by others"; on a grid of 10 cells a metre, each of them a keyword; the edges of his view as two lines, dashed with "estimated from the run" in the legend when the head is not measured, and a ring on whose view it is; a video is drawn from a named player (`player=`), since the one the layer picks changed 19 times in a passage of 15 s (`research/checks/video_flicker.py`) | on the turf, and the view from his eyes |
| pitch | `pitch_length`, `pitch_width`, `home_team_side` per period | each match at its own size | the same |
| match context | competition and season, round, teams, date from the sheet; the score at the frame from the timeline's goals, each counted for the team the running score says it counts for (`trackviz.timeline`); the clock from `timestamp` | title, header chips, the viewer's score bug in the chips' row (each team's kit, the score, the clock), and a footer that credits the data as the provider asks of work built on it, "Created using SkillCorner Open Data" (Open Data #1 to #5) | the viewer's header, with the same credit |

## Context on every event

Filters over any event type, and the header of a figure. The viewer's lists of clips go by the type,
the subtype, the team, the player, the half, the line broken, whether the pass arrived and a goal
within 10 s, and by the provider's own filters (`architecture.md`, "The 3D viewer").

| what | fields | draws as |
|---|---|---|
| the score | `game_state` (drawing, winning or losing at the event's start), `team_score`, `opponent_team_score` (p. 34) | a filter, and the header chip |
| the phase around it | `team_in_possession_phase_type`, `team_out_of_possession_phase_type`, and the current team's previous and next phase types in and out of possession (pp. 34-37) | a filter; the next phase drawn as what happened next |
| what came of it | `lead_to_shot`, `lead_to_goal` (within 10 s, p. 44), `lead_to_different_phase` | a filter, drawn as what happened next |
| the move it belongs to | the links between events: the possession an option, run or engagement happened in, the run that made an option, the option a pass targeted, the option an engagement bore on, and every event's phase (`trackviz.events.links` and `story`) | the whole move lit when one of its events is picked, and drawn whole as a map of its own ("Event maps") |
| the provider's own filters | the compositions SkillCorner's articles write out over these columns, 22 presets with their article (`trackviz.presets`): under pressure, out of possession, playing out from the back, midfielders off the ball and the scouting filters over engagements; those that chain an option to the receiver's next possession take the one after the passer's, the option's player's (`presets.received`) | `preset=` on any figure keeps among the frame's events of its type only those it selects, for every layer, credited in the caption; and the timeline marks where each of them falls, over the window round the frame or over its half, with the goals |

## Player possessions

The possession of the player on the ball, first touch to last (p. 6).

| what | fields | draws as |
|---|---|---|
| how it began and ended | `start_type`, `end_type`, `game_interruption_before`, `game_interruption_after` (pp. 39-41) | icons at the start and end; the restart named |
| the pass | `pass_outcome` (successful, unsuccessful, offside), `pass_distance`, `pass_range`, `pass_direction`, `high_pass` (pp. 42-43, 66) | an arrow coloured by outcome, marked when the ball rose above 1.8 m |
| the target | `player_targeted_*`: position at the pass and at the reception, `xthreat`, `xpass_completion`, `dangerous`, `difficult_pass_target` (pp. 54-60) | the targeted option ringed |
| pressure on the carrier | `overall_pressure_start` and `_end`, `reception_difficulty_start`, `space_constraint_start`, `time_to_impact_start` and `_end`, `passing_option_ease_start` and `_end`, 1 to 5 | a ring round the carrier in the pressure's red, as wide as the band taken by the frame, the start's until his last touch and the end's on it, none at level 1, the legend keying the other four widths by the band's words; the overall pressure, or any of the other four by keyword (`trackviz.possession`) |
| pressure, every frame | the opponents' minimum arrival time at the carrier's spot (Narizuka et al. 2026, `trackviz.pressure.ArrivalPressure`), from the causal velocities, derived here; how it ranks with the provider's pressure is measured by `research/checks/arrival_pressure.py` | a curve on the timeline, the strip under the pitch, over the 10 s before the frame and the 5 s after it, 0 s on top so it rises as the pressure does, solid to the frame and faded after it, a gap while nobody holds the ball; the team on the ball, by the phases, a bar in its shirt along the strip's floor; a figure with the strip takes the column beside the pitch (`trackviz.viz.timeline`); recomputed on a moved frame |
| value | the twelve EPV columns, for and against, at the start, the end and the pass reception | the carrier's row of the table beside the pitch: the change the possession made carrying the ball (`possession_epv_total`) and the change its pass made (`pass_epv_total`), apart, as the provider splits them, any of the twelve by keyword, credited to SkillCorner; never in the header, which keeps the match's chips alone |
| style of the touch | `one_touch`, `quick_pass`, `carry`, `forward_momentum`, `is_header`, `hand_pass` (pp. 76-77) | a word in the event strip |
| options on offer | `n_passing_options` and its breakdowns (ahead, line-breaking, dangerous and difficult, at start and end; pp. 78-81) | the count in the carrier's row, any breakdown by keyword |
| the passing moment | the pass: the possession's last frame when it ends in one, its targeted option's `peak_passing_option_frame` on every possession that has one (`trackviz.events.passing_moments`) | `Scene.passing_moment` gives the frame, to draw any figure there |

## Passing options

A team-mate the provider's receiver model rates a likely target, score above 0.6 for at least
0.3 s (p. 7), plus any player actually targeted.

| what | fields | draws as |
|---|---|---|
| the three values | `passing_option_score`, `xthreat`, `xpass_completion` (p. 68); three different quantities (`data_specs/sample_sizes.md`) | a lane from the carrier widening to 0.06 + 0.94 (xThreat / p99)^0.75 m, p99 the open data's 99th percentile, so the weak options stay thin; its opacity xPass; the live option with the highest xPass edged in green and the one with the highest xThreat in red, each edge keyed in the legend, "Safest" and "Most dangerous", and its word by its receiver when the figure asks for words, since the two colours alone do not tell a colour-blind reader which is which; off the pitch, under the lanes' key (xT 0.01, 0.05 and 0.10, and each edge), both values and accessible-space's xC, the expected completion of a pass towards the option, in a table beside it, a row per receiver keyed by his token, the highest of each column in bold, its columns, rows, order and bold each a keyword |
| thresholds | `dangerous` (xThreat above 0.02, p. 67), `difficult_pass_target` (xPass below 0.65, p. 68), `predicted_passing_option` (p. 69) | a filled or hollow arrow head; never dashed, which means not real |
| the passing moment | `peak_passing_option_frame` (p. 69) | the arrow at full strength at that frame, faded before and after |
| what happened | `targeted`, `received`, `received_in_space` (nearest opponent 3 m or more, p. 44) | the targeted option's player ringed, and what came of each option in the table's Outcome column, "Received", "Targeted" or "Not used", as a run's says it |
| line breaks | `organised_defense`, `defensive_structure` (e.g. 442), `n_defensive_lines`, `first_line_break`, `second_last_line_break`, `last_line_break`, `furthest_line_break`, each through or around (pp. 70-74) | a badge on the arrow: which line, through or around |
| position | `pass_ahead` (3 m ahead, p. 67), `inside_defensive_shape_*` (p. 63), `n_opponents_bypassed` (p. 75) | in the tooltip |
| the run behind it | `associated_off_ball_run_subtype` (p. 33) | the option's arrow joined to its run |
| in view | how well the passer sees each option: the mean of Bekkers' field with what the others hide over Arbués-Sangüesa et al. 2020's region, a disc of 5 m radius round the receiver joined to a tube 2 m wide from the passer, inside the pitch, 1 only for a region whole along his head and near (`trackviz.player_view.OptionsInView`); where the pose measures his head, and with `estimated=True` where the run estimates it | a ring on each receiver in the vision's blue, as wide as the value, none at 0, and the value in a table beside the pitch as "In view"; dashed where the head is estimated, and the legend's heading says so; read with the passer's vision field under it, muted (the vision layer, with `player=` the passer when nobody is on the ball) |

In the player's view the options are the objects tested against the field of view. Whether each
one was inside it at the passing moment is the question the idea starts from, and the row above
answers it at any frame, the passing moment through `Scene.passing_moment`; where the head stopped
before the pass is not read (Body pose, below).

## Off-ball runs

At least 0.7 s above 15 km/h, on screen for 0.5 s, and a passing option during or just after the
run (pp. 6-7).

| what | fields | draws as |
|---|---|---|
| the run | subtype (behind, coming short, cross receiver, dropping off, overlap, pulling half-space, pulling wide, run ahead of the ball, support, underlap), `speed_avg_band` (p. 24) | the path from the tracking between the run's frames, in the neutral ink and bold, since the runs are the figure's point (`trackviz.runs`): the part run so far a comet, thin and faint at its tail; the rest a faded comet of its own, thin at the runner and round at the end, never dashed, which means not real; the subtype in the provider's words, by the runner when the figure asks for words, never his name and no ring under him; where one run of a runner hands over to the next and the two overlap for a few frames, the later is his run under way, its word, its row and its path |
| its shape | `trajectory_angle` and `trajectory_direction`, relative to the attack (p. 24), `in_to_out`, `out_to_in` (p. 48), `distance_covered` (p. 47), `location_to_player_in_possession_*` (ahead, same line or behind, p. 25) | filters; drawn on the tracking, a right-to-left row's angle turns by 180 degrees |
| its effect | `push_defensive_line`, `break_defensive_line`, `intended_run_behind` (behind runs only, pp. 82-83), `delta_to_last_defensive_line_*`, `separation_*`, `n_opponents_overtaken` | badges at the end of the path |
| its value | `xthreat`, `xpass_completion`, `targeted`, `received` at the passing moment, the frame of the option the run made (p. 10; `trackviz.events.passing_moments`) | as for passing options, by keyword: the run at full strength on its passing moment and faded off it, kept on until that moment where it comes after the run's end, and its xT, xPass and what came of it, "Received", "Targeted" or "Not used", in its runner's row of the table; `dangerous` is xThreat above 0.02 (p. 67), which the xT says |
| the next five seconds | runs whose `frame_start` falls in (*t*, *t* + 5 s] | each runner's next run as a faded comet from where he stands to where it ends, its subtype after "Next:"; past and future told apart by transparency (Stein et al. 2018) |

## On-ball engagements

A defender pressing, pressuring or containing the carrier, from the provider's GNN-LSTM (p. 8).

| what | fields | draws as |
|---|---|---|
| the engagement | subtype: pressing, pressure, counter press (within 3 s of a turnover), recovery press, other (pp. 20-22) | a lane in the pressure's red from the defender to the carrier, the subtype in the provider's words by the defender when the figure asks for words (`trackviz.engagements`); the carrier is the player targeted on every engagement |
| the run into it | `frame_physical_start`, the frame the defender went above 15 km/h (p. 8) | the defender's trail from that frame |
| the chain | `pressing_chain`, `pressing_chain_index`, `index_in_pressing_chain`, `pressing_chain_length`, `pressing_chain_end_type` (regain or disruption) (pp. 86-87) | a line through where each of its engagements began so far, a point on each, placed with the engaging team's side; each one's place, "3 of 4", and how the chain ended in its defender's row of the table, since a number on the pitch would cover the players |
| two on one | `simultaneous_defensive_engagement_same_target` and its rank | both links drawn |
| distance and side | `interplayer_distance_start`, `_end`, `_min`, `goal_side_start`, `_end` (pp. 61-62) | in the tooltip |
| what it did | `force_backward`, `beaten_by_possession`, `beaten_by_movement`, `stop_possession_danger`, `reduce_possession_danger` (pp. 44-46) | by keyword, the Outcome column of the defender's row; beside the pitch it makes the table outgrow its column on some frames, so by default the row holds the chain alone |
| the option it took away | `affected_line_breaking_passing_option_*`: which line, its xThreat, whether the carrier still tried it (pp. 85-86) | a line from the carrier to that option's player, struck through |
| the carrier's odds | `xloss_player_possession_*`, `xshot_player_possession_*` (pp. 52-53), one value on every engagement of a possession | xLoss and xShot at the possession's start in the carrier's row of the possession's table, by keyword |

## Lines, block and phases

- **The last defensive line.** `last_defensive_line_x` and `_height` from the events (un-mirrored,
  p. 63) and, every frame, the last defender from the tracking, the deepest outfield opponent,
  which is the provider's definition recomputed (`data_specs/sample_sizes.md`, "Provider
  attributes recomputed from the tracking"). In 2D (`trackviz.block.LastLine`) a line across the
  pitch in the defending team's shirt, with its distance from its own goal in the margin over the
  top touchline; from the tracking by default, of the possession's opponents, since at a
  turnover's first touch the phase can still be the other team's, and the provider's value, the
  start's and from the last touch the end's, with `source="provider"`; the caption says which.
- **The defensive structure.** `defensive_structure` and `n_defensive_lines` when
  `organised_defense` holds (pp. 12-15). The provider gives the structure, not which player sits in
  which line; `trackviz.recompute.defensive_lines` fills the structure's rows with the outfield
  defenders in order of depth, and its line count equals the provider's on every completed pass.
  In 2D (`trackviz.block.DefensiveLines`) each row of two or more is the segments joining its
  players across the pitch, under the tokens, in the defending team's shirt, from the structure of
  the player possession under way; with no organised defence read, nothing is drawn and the title
  says so.
- **The pass lines.** Each line of pressure drawn as the segments linking its players (p. 15), and
  every option or pass that breaks the first, the second-last or the last line marked on it: through
  when it sits between the line's widest players, around when beyond them, whether or not the pass
  was played (pp. 70-74, and the provider's metric explainers). In 2D (`trackviz.block.PassLines`)
  the lines are `DefensiveLines`' rows; each live option that breaks one is its straight pass from
  the carrier in the options' colour with a point where it crosses each line, a line held flat past
  its end player to where an option goes around it, and the furthest line it breaks, "Through the
  last line" or "Around the first line", by the receiver when the figure asks for words. On the real
  frames the provider's flags are drawn; on a moved frame, `recompute.line_break`, whose agreement
  with them `research/checks/line_breaks.py` measures.
- **The block.** The provider's team shape is "the smallest convex polygon that contains all the
  players from the opponent team" (p. 63): the hull, recomputed from the tracking every frame, and
  the recomputation agrees with the provider's `inside_defensive_shape_*` flags on most events
  (`data_specs/sample_sizes.md`). The phases add each team's width and length at their start and
  end. In 2D (`trackviz.block.Block`) the hull is mplsoccer's, in the
  defending team's shirt, of the team out of possession in the phase under way, the keeper
  included unless left out; its width and depth are the team's extent across and along the pitch,
  which is how the phases' width and length are measured, the keeper included, drawn as dimension
  lines in the pitch's margin, the width's beyond the goal the block defends. The tracking's own
  possession changes hands at every touch of the other team and parts from the phases on many
  frames, so the block reads the phases (`research/checks/block_sources.py`).
- **Phases of play.** In and out of possession at frame *t* (pp. 18-20): in 2D
  (`trackviz.phases.Phases`) its words head its key in the legend, "Sydney FC: create against a
  medium block", over the point where it began, the ball's spot at its first frame, since the
  header keeps one layout for every figure; a band on the video's timeline and in the 3D menu.
  `team_possession_lead_to_shot` and `_goal` mark what came next.
- **Formations and roles.** unravelsports' EFPI (`trackviz.formations`) gives each team's formation
  and each player's role in it on every frame, the team's positions averaged over 5 s windows and
  matched to mplsoccer's templates, read through kloppy's SkillCorner reader and cached per match.
  In 2D each formation is the lines of its template, the players of a line joined across the pitch
  in the team's shirt, keyed by the team and the formation with the ball or without it, as the
  phases say; the team without the ball's outfield roles, or the other's (`team=`), go back to front
  in a table beside the pitch, and over the players when the figure asks for words. How often the
  formation changes and how it agrees with the provider's `defensive_structure` is measured by
  `research/checks/efpi_formations.py`, its output saved beside it: the number in the last line
  holds, the full name moves. Read once per match, it is not offered on a moved frame.
- **Channels and thirds.** The provider's grid of five channels and three thirds, an option of
  every figure's pitch (`grid=True`, or "channels" or "thirds" alone): the channels split at the
  goal area's and the penalty area's sides, and the thirds at a sixth of the match's length either
  side of halfway, where the provider's own labels split on 17 of the 20 matches; on three of the
  106 m pitches its thirds split at 17.5 m, 0.17 m nearer halfway
  (`research/checks/channels_thirds.py`, exploratory). Drawn at half the lines' opacity, so it
  reads as a guide and not as a marking.

### The offside layer

A filter, not a verdict. At frame *t* it lights:

- the player on the ball;
- the defender who sets the line, the second-last opponent, and the line across the pitch in the
  blue of what a model points at without taking a side;
- in red, the colour of what is bad, the attackers in an offside position: in the opponents' half,
  nearer their goal line than both the ball and the second-last opponent. How often that happens,
  by the tracking's possession and as the layer reads it, is in `data_specs/sample_sizes.md`,
  "Offside positions in the tracking";
- the passes the provider labelled `offside` (`pass_outcome`, p. 42), as its label.

In 2D (`trackviz.offside.Offside`) the line runs between the touchlines, keyed by when it was
judged, now or at the pass or the shot; the defender who sets it is ringed in its colour; each
attacker in an offside position is ringed in red where he stands, with a red line where his
furthest point was when the play was judged. Asked for words, a held line carries an "At the pass"
or "At the shot" tag over the touchline its end stands clearest at, each attacker in an offside
position "Offside position" over him, since a red ring alone does not stand out on a red or a
green shirt for a colour-blind reader (WCAG 2.1, SC 1.4.1; Western Sydney's and Western United's
shirts sit under the check's target of 8 from that red, `research/checks/design_audit.py`, M10),
and the receiver of a pass the provider labelled offside "Called offside". The player on the ball
is the one the tokens ring; with the ball in flight the layer rings, in their ink, the one who
played it, on the ball when the play was judged. The positions are read off each body's extent
wherever the players carry it (x_min, x_max), dashed where the body that sets a part is imputed,
and off the tracked point otherwise. In the pose matches the scene serves the extents of the
bodies the 3D viewer's build of the whole match cached (`Scene.bodies`): the bodies the 3D page
draws, so the 2D reads the same line, on a tracking frame halfway between two pose frames read
halfway between their two extents and imputed where either body is (`offside.extents`). A body
cached for another tracking or pose than the one on disk is not read. `bodies=False` reads the
tracked points everywhere, and on a moved frame a moved player's body goes with him along x.

The point is the situations, not the whistled offsides that video analysis already filters: a
player standing offside who should not have been, because in another move the ball reaches them.
Positions come from the tracked point in all twenty matches and, in the two pose matches, from the
body as drawn: the avatar fitted to the pose, every part of it but the arms below the armpit line
that Law 11 sets (`trackviz.avatar`), so the line meets the body on screen. Where a player has no
pose at that moment the body is imputed, and a line it sets is drawn dashed. The viewer reads the
line and the positions live, on every frame, for the team on the ball; from a pass or a shot, on
the frame where the ball meets the boot as drawn, the moment the Law judges, it holds them, marked
"At the pass" or "At the shot", until anyone's next touch. `trackviz.offside.judged` gives the Law's
own reading for analysis, every frame as the last touch found it. The legend says where the receiver
stood against the line at each of the last three passes. Never an offence: that needs involvement in
play and a referee,
and semi-automated offside technology judges it on body parts at 50 Hz [REPORT].

The attacking team is the one whose player last played the ball, as Law 11 reads it
(`trackviz.offside.moments`): an opponent's deliberate play changes it, an opponent's rebound,
deflection or save does not, and the ball out of play ends it until the next touch. Around a
contested ball the tracking's per-frame possession can already name the other team: in the goal of
1996435 it names the defending side from frame 28183 to 28217, across the cross and the finish,
which would turn the line around mid-move.

## Event maps

Many events of one match, team or player in one figure, as Opta Analyst's and SkillCorner's own
graphics draw them (`trackviz.maps`), over a span of the match a keyword chooses (`span=`), the
whole match by default, the frame's half, the phase or the team possession under way at the
frame, or a pair of frames. A map is the one layer that is not a filter of the frame, so its
figure draws no player, no ball and no ring on the carrier. The score bug carries the span where a
frame's clock stands and the score at the span's end. The legend keys what a map counts, the runs,
the line-breaking passes and the presses, by the count drawn in a disc, under `who=` too, and the
move and the zones by what they draw, as their references do; it ends on the way the team in focus
attacks, which is left to right on every map with each half turned for it. The caption says what
the map counts before the credits. A map draws alone or beside maps of its span, never beside a
layer of one frame or a preset, and the video and the 3D page leave it out; read on the provider's
events and the span's tracking, it is not offered on a moved frame.

| map | fields | draws as |
|---|---|---|
| the move (`move_map`) | the provider's team possession, its player possessions from `first_player_possession_in_team_possession` to `last_player_possession_in_team_possession`, cut where a half starts, since the flag runs on through half-time where a team ends a half on the ball; `end_type`, `carry`, the targeted player at the pass and at the reception; the ball's tracked flight after a shot | each possession's first touch a disc as wide as a token in the team's shirt holding the shirt number; the carrier's tracked path as a comet where the provider marks a carry; each pass an arrow from where it was struck to where the next possession began, stopping at that disc's edge, and a pass that ends the move to its target's reception; a shot an arrow in red to where the ball crosses the goal line or else gets deepest, since after a goal the tracked ball stops short of the line and runs along it; the move an event belongs to (`event=`), or the one under way at the frame |
| off-ball runs (`run_map`) | the provider's runs of a team or of one player (`player=`), the subtypes asked for | each run its runner's tracked path from its first frame to its last, a path of its own, the comet in the neutral ink, counted; a run whose runner the tracking holds on none of its frames neither drawn nor counted |
| line-breaking passes (`line_break_map`) | a player possession that ends in a pass marked `furthest_line_break`, completed by `pass_outcome` unless every one tried is asked for (`completed=False`), the team's, its opponent's or both (`passes=`) | an arrow from where it was struck to its reception, or to its target at the pass where there is none, in each team's shirt, each team counted |
| where a team presses (`press_map`) | the provider's on-ball engagements of the four kinds that are pressure, `other` being proximity in the provider's articles, at the defender's spot | a density in the pressure's red at full strength at its peak, each press spread over the Gaussian kernel's width that best predicts each press from the others by leave-one-out likelihood, named in the caption, where Scott's rule reads one Gaussian and smooths several foci into one; counted; under ten presses no density, the title says so and the caption defines a press without a width |
| zones of control (`zone_map`) | each player possession's first touch, in the zones of the provider's five channels by sixths of the length, the grid its thirds halve | each zone in the shirt of the team that began more than 55% of the possessions there, as Opta Analyst's zones of control fill theirs, and empty where neither did or fewer than ten began there, the fewest at which one more possession moves a zone's share by less than the band between 45% and 55%, since with n it moves it by 1/(n + 1) at the most |

## Season profiles, per player

- **Speed cap.** `psv99` from the physical aggregates caps the speed the annealing may give a
  player whose velocity it searches (`trackviz.annealing.speed_caps`). It is the 99th percentile
  of the player's speeds between 15 and 40 km/h, below the true peak (SkillCorner Open Data #1),
  so a cap on it errs on the safe side. The aggregates cover most, not all, of the players who
  appear (`data_specs/sample_sizes.md`), and each player can hold several rows, one per team and
  position group, so the cap is the highest of his rows, and the median of the others' for a
  player with none.
- **Off-ball run and passing profiles**: tooltips in the viewer, never a match fact on a match
  figure.

## Body pose, two matches

- **The body.** 29 joints at 25 fps, each with its 90th-percentile error: in 3D the MHR avatar
  fitted to them, its feet planted where they stand (`trackviz.avatar`) and its kit standing off the
  skin (`trackviz.kit`), in 2D torso and head arrows with the error drawn as a halo.
- **No pose at that moment.** The broadcast camera did not see the player, so the body is imputed.
  It takes the joints of a measured body of the two pose matches that moved as the tracking moves
  him, by where its point was 0.4 and 0.2 s before and will be 0.2 and 0.4 s after, looked up
  every 12 pose frames and followed in between; those joints are fitted, lifted in a run's flight
  and planted as a measured body's are, after the measured ones and over his own rows alone, so
  a measured body is drawn the same with them or without them (`trackviz.strides`,
  `tests/test_avatar.py`). It is drawn grey with an optional dashed ring and "estimated" by the
  name. What it shows is how a footballer moves at that speed and turn, never what this one did.
  Covered and dressed again, a measured body lies nearer its own joints than a standing one only
  when it runs, 27.4 cm against 29.9 at 4 to 6 m/s; under 2 m/s the standing stance, an average
  posture, lies nearer, 22.0 against 24.5 (`research/checks/render3d_strides.txt`).
- **The head.** Yaw and pitch give the player's view and a measured vision cone, drawn crisp, both
  checked against the pose's joints (`research/checks/head_pitch.py`). The legend says head
  direction, never gaze: in football scanning the eyes do most of a gaze shift (Saito, Kizuka & Ono,
  bioRxiv 2025), so the pose shows where the head points, not what the eyes fixed
  (`trackviz.vision`). In 3D the field has a height too: a point in the air, the ball's among them,
  counts only between 75 degrees under and 60 over where the head points, the field Spector (1990)
  gives the eyes, and the legend says whether the ball is in view.
- **Scans are not counted.** A scan lasts a median 0.34 s (Aksum et al. 2021) and only the 25 fps
  pose could show one, but on this pose every threshold of Kokubu et al. 2026's detector counts more
  the faster the player runs, and none reproduces Jordet et al. 2020's pattern by position
  (`research/checks/scan_thresholds.py`). The turns show in the measured head and in the vision
  field, frame by frame, without a count. Nor are the head's stops read, the stretches where it
  holds still, which follow running speed on this pose as the scans do
  (`research/checks/head_stops.py`).
- **Body shape on the ball.** The torso's direction relative to the direction of attack, in the
  forward, sideways and backward bins coaches use (Jordet et al. 2020).

## On a moved frame

`trackviz.whatif.move` copies a frame with some players somewhere else, each one flagged as moved
and keeping the velocity he had unless he is given another, and `whatif.real` returns the frame
nobody moved. When a player is moved, each layer either recomputes or leaves the frame:

- **Recomputed with the provider's written definition**: the team shape and who is inside it,
  opponents and teammates ahead, the distances to the carrier, to the target and to the nearest
  opponent, goal side, opponents within 5 m, ahead, same line or behind, and the last defensive
  line. On the real frames these recomputations agree with the provider's values on most events
  (`data_specs/sample_sizes.md`, "Provider attributes recomputed from the tracking"), and
  `whatif.attributes` gives them for every event under way on the players as they stand.
- **Recomputed with a published model**: pitch control, dominant regions, accessible space, pass
  completion anywhere, Pressing Intensity, the block and its lines, which lines an option crosses
  and how, marking, the vision field and occlusion, offside positions, and OBSO where an xG is
  supplied.
- **Not offered**: the provider's models whose definition is not written (EPV, xThreat, xPass, the
  option score, the engagement and run classifications, xloss and xshot, the pressure and
  difficulty bands, the phases) and every outcome of the real move (`targeted`, `received`,
  `pass_outcome`, `lead_to_shot`). They stay on the real frame, and the moved frame says they are
  absent.

In 2D `canvas.figure` takes the moved frame in place of a frame's id and draws it as not real. A
moved player's token is edged in dashes, a dot in his team's colour marks where he really was,
joined to him by a dashed line, and a velocity that was moved too is a dashed arrow. A layer that
does not recompute leaves the pitch, the title and the caption, and the legend lists it under "Not
on a moved frame" with what each of the other layers leaves out (`Layer.absent`), the provider's
xT and xPass under the passing options. The legend ends on "Moved players", which keys the dashed
edge, the dot and the arrow and, where the column has the room, lists how far each one stands from
his real spot. A field has no outline to dash, so under a field the tokens and the legend are
what say the frame is moved.

On the 3D page a player is dragged to another spot, and every layer that recomputes in Python is
worked out again on the tracked frame nearest the clock. The offside positions, the dominant
regions and the vision are read by the page off the bodies as drawn
(`prototypes/viewer3d/check_moved.py`). Every other one runs as a port of its model in JavaScript
(`trackviz.viewer.ports`), which reads the frame as `trackviz.viewer.moved` hands it, the cache's
own numbers to the bit, and gives the numbers its layer gives in Python within the tolerance it
states, read in node (`prototypes/viewer3d/check_ports.py`) and in the page itself
(`check_ports_page.py`). What it draws is dashed, and the provider's models stay off that frame,
as in 2D.

The annealing optimises only what recomputes (`trackviz.annealing`). Its suggestion is a moved
frame, drawn as one, with the objective on the frame as it was and with the suggestion in the
legend; its objectives and its limits are in `trackviz.annealing`, and how far it gets is measured
by `research/checks/annealing.py`.

## Not drawn

- `is_detected`, `fully_extrapolated` and `image_corners_projection` (a decision).
- The matching flags (`is_*_matched`): they describe how the events were built, not the game.
