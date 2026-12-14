# Fields

Written by `audit_fields.py`; do not edit by hand. Every field the open data carries,
and how full it is. PP is a player possession, PO a passing option, OBE an on-ball
engagement and OBR an off-ball run.

## Dynamic events

94,361 rows and 322 columns over the 20 matches. Each cell
is the share of rows of that event type where the field is filled.

| column | PP | PO | OBE | OBR | values |
|---|---|---|---|---|---|
| `event_id` | 1.00 | 1.00 | 1.00 | 1.00 | 5,831 distinct |
| `index` | 1.00 | 1.00 | 1.00 | 1.00 | 5,656 distinct |
| `match_id` | 1.00 | 1.00 | 1.00 | 1.00 | 20 distinct |
| `frame_start` | 1.00 | 1.00 | 1.00 | 1.00 | 40,180 distinct |
| `frame_end` | 1.00 | 1.00 | 1.00 | 1.00 | 29,591 distinct |
| `frame_physical_start` |  |  | 1.00 |  | 14,807 distinct |
| `time_start` | 1.00 | 1.00 | 1.00 | 1.00 | 38,006 distinct |
| `time_end` | 1.00 | 1.00 | 1.00 | 1.00 | 28,599 distinct |
| `minute_start` | 1.00 | 1.00 | 1.00 | 1.00 | 97 distinct |
| `second_start` | 1.00 | 1.00 | 1.00 | 1.00 | 60 distinct |
| `duration` | 1.00 | 1.00 | 1.00 | 1.00 | 154 distinct |
| `period` | 1.00 | 1.00 | 1.00 | 1.00 | `1` 48,404, `2` 45,957 |
| `attacking_side_id` | 1.00 | 1.00 | 1.00 | 1.00 | `2` 47,326, `1` 47,035 |
| `attacking_side` | 1.00 | 1.00 | 1.00 | 1.00 | `right_to_left` 47,326, `left_to_right` 47,035 |
| `event_type_id` | 1.00 | 1.00 | 1.00 | 1.00 | `7` 48,308, `8` 18,710, `9` 17,445, `1` 9,898 |
| `event_type` | 1.00 | 1.00 | 1.00 | 1.00 | `passing_option` 48,308, `player_possession` 18,710, `on_ball_engagement` 17,445, `off_ball_run` 9,898 |
| `event_subtype_id` |  |  | 1.00 | 1.00 | 15 distinct |
| `event_subtype` |  |  | 1.00 | 1.00 | 15 distinct |
| `player_id` | 1.00 | 1.00 | 1.00 | 1.00 | 270 distinct |
| `player_name` | 1.00 | 1.00 | 1.00 | 1.00 | 270 distinct |
| `player_position_id` | 1.00 | 1.00 | 1.00 | 1.00 | 19 distinct |
| `player_position` | 1.00 | 1.00 | 1.00 | 1.00 | 19 distinct |
| `player_in_possession_id` |  | 1.00 | 1.00 | 1.00 | 267 distinct |
| `player_in_possession_name` |  | 1.00 | 1.00 | 1.00 | 267 distinct |
| `player_in_possession_position_id` |  | 1.00 | 1.00 | 1.00 | 19 distinct |
| `player_in_possession_position` |  | 1.00 | 1.00 | 1.00 | 19 distinct |
| `team_id` | 1.00 | 1.00 | 1.00 | 1.00 | 13 distinct |
| `team_shortname` | 1.00 | 1.00 | 1.00 | 1.00 | 13 distinct |
| `x_start` | 1.00 | 1.00 | 1.00 | 1.00 | 9,919 distinct |
| `y_start` | 1.00 | 1.00 | 1.00 | 1.00 | 7,006 distinct |
| `channel_id_start` | 1.00 | 1.00 | 1.00 | 1.00 | `3` 27,996, `1` 16,750, `5` 16,590, `4` 16,552, `2` 16,473 |
| `channel_start` | 1.00 | 1.00 | 1.00 | 1.00 | `center` 27,996, `wide_left` 16,750, `wide_right` 16,590, `half_space_right` 16,552, `half_space_left` 16,473 |
| `third_id_start` | 1.00 | 1.00 | 1.00 | 1.00 | `2` 47,458, `1` 23,750, `3` 23,153 |
| `third_start` | 1.00 | 1.00 | 1.00 | 1.00 | `middle_third` 47,458, `defensive_third` 23,750, `attacking_third` 23,153 |
| `penalty_area_start` | 1.00 | 1.00 | 1.00 | 1.00 | `False` 90,471, `True` 3,890 |
| `x_end` | 1.00 | 1.00 | 1.00 | 1.00 | 10,165 distinct |
| `y_end` | 1.00 | 1.00 | 1.00 | 1.00 | 7,023 distinct |
| `channel_id_end` | 1.00 | 1.00 | 1.00 | 1.00 | `3` 25,444, `1` 18,470, `5` 18,221, `4` 16,230, `2` 15,996 |
| `channel_end` | 1.00 | 1.00 | 1.00 | 1.00 | `center` 25,444, `wide_left` 18,470, `wide_right` 18,221, `half_space_right` 16,230, `half_space_left` 15,996 |
| `third_id_end` | 1.00 | 1.00 | 1.00 | 1.00 | `2` 44,217, `3` 26,586, `1` 23,558 |
| `third_end` | 1.00 | 1.00 | 1.00 | 1.00 | `middle_third` 44,217, `attacking_third` 26,586, `defensive_third` 23,558 |
| `penalty_area_end` | 1.00 | 1.00 | 1.00 | 1.00 | `False` 88,337, `True` 6,024 |
| `associated_player_possession_event_id` |  | 1.00 | 1.00 | 1.00 | 1,135 distinct |
| `associated_player_possession_frame_start` |  | 1.00 | 1.00 | 1.00 | 15,505 distinct |
| `associated_player_possession_frame_end` |  |  | 1.00 |  | 11,720 distinct |
| `associated_player_possession_end_type_id` |  |  | 1.00 |  | `1.0` 13,804, `5.0` 2,370, `2.0` 679, `4.0` 351, `3.0` 230, `6.0` 11 |
| `associated_player_possession_end_type` |  |  | 1.00 |  | `pass` 13,804, `possession_loss` 2,370, `shot` 679, `foul_suffered` 351, `clearance` 230, `unknown` 11 |
| `associated_off_ball_run_event_id` |  | 0.20 |  |  | 595 distinct |
| `associated_off_ball_run_subtype_id` |  | 0.20 |  |  | 10 distinct |
| `associated_off_ball_run_subtype` |  | 0.20 |  |  | 10 distinct |
| `game_state_id` | 1.00 | 1.00 | 1.00 | 1.00 | `3` 38,970, `2` 28,442, `1` 26,949 |
| `game_state` | 1.00 | 1.00 | 1.00 | 1.00 | `drawing` 38,970, `losing` 28,442, `winning` 26,949 |
| `team_score` | 1.00 | 1.00 | 1.00 | 1.00 | `0` 47,368, `1` 30,676, `2` 11,815, `3` 4,308, `4` 194 |
| `opponent_team_score` | 1.00 | 1.00 | 1.00 | 1.00 | `0` 47,385, `1` 29,285, `2` 12,138, `3` 5,191, `4` 362 |
| `phase_index` | 1.00 | 1.00 | 1.00 | 1.00 | 490 distinct |
| `player_possession_phase_index` | 1.00 |  |  |  | 32 distinct |
| `first_player_possession_in_team_possession` | 1.00 |  |  |  | `False` 14,712, `True` 3,998 |
| `last_player_possession_in_team_possession` | 1.00 |  |  |  | `False` 14,712, `True` 3,998 |
| `lead_to_different_phase` | 1.00 |  |  |  | `False` 11,261, `True` 7,449 |
| `issued_from_different_phase` | 1.00 |  |  |  | `False` 11,261, `True` 7,449 |
| `n_player_possessions_in_phase` | 1.00 |  |  |  | 21 distinct |
| `team_possession_loss_in_phase` | 1.00 |  | 1.00 |  | `False` 20,300, `True` 15,855 |
| `team_in_possession_phase_type_id` | 1.00 | 1.00 | 1.00 | 1.00 | 9 distinct |
| `team_in_possession_phase_type` | 1.00 | 1.00 | 1.00 | 1.00 | 9 distinct |
| `team_out_of_possession_phase_type_id` | 1.00 | 1.00 | 1.00 | 1.00 | 9 distinct |
| `team_out_of_possession_phase_type` | 1.00 | 1.00 | 1.00 | 1.00 | 9 distinct |
| `current_team_in_possession_next_phase_type_id` | 0.98 |  |  |  | 14 distinct |
| `current_team_in_possession_next_phase_type` | 0.98 |  |  |  | 14 distinct |
| `current_team_out_of_possession_next_phase_type_id` | 0.98 |  |  |  | 14 distinct |
| `current_team_out_of_possession_next_phase_type` | 0.98 |  |  |  | 14 distinct |
| `current_team_in_possession_previous_phase_type_id` | 0.98 |  |  |  | 15 distinct |
| `current_team_in_possession_previous_phase_type` | 0.98 |  |  |  | 15 distinct |
| `current_team_out_of_possession_previous_phase_type_id` | 0.98 |  |  |  | 15 distinct |
| `current_team_out_of_possession_previous_phase_type` | 0.98 |  |  |  | 15 distinct |
| `game_interruption_before_id` | 0.09 |  | 0.07 |  | 11 distinct |
| `game_interruption_before` | 0.09 |  | 0.07 |  | 11 distinct |
| `game_interruption_after_id` | 0.10 |  | 0.12 |  | 12 distinct |
| `game_interruption_after` | 0.10 |  | 0.12 |  | 12 distinct |
| `start_type_id` | 1.00 |  |  |  | 13 distinct |
| `start_type` | 1.00 |  |  |  | 13 distinct |
| `end_type_id` | 1.00 |  | 0.25 |  | 11 distinct |
| `end_type` | 1.00 |  | 0.25 |  | 11 distinct |
| `pass_angle_received` | 0.67 |  |  |  | 10,618 distinct |
| `pass_direction_received_id` | 0.67 |  |  |  | `3.0` 3,654, `4.0` 3,500, `1.0` 3,029, `2.0` 2,437 |
| `pass_direction_received` | 0.67 |  |  |  | `sideway_left` 3,654, `sideway_right` 3,500, `forward` 3,029, `backward` 2,437 |
| `pass_distance_received` | 0.67 |  |  |  | 3,155 distinct |
| `pass_range_received_id` | 0.67 |  |  |  | `1.0` 6,511, `2.0` 5,345, `3.0` 764 |
| `pass_range_received` | 0.67 |  |  |  | `short` 6,511, `medium` 5,345, `long` 764 |
| `pass_outcome_id` | 0.86 |  |  |  | `1.0` 13,449, `2.0` 2,561, `3.0` 62 |
| `pass_outcome` | 0.86 |  |  |  | `successful` 13,449, `unsuccessful` 2,561, `offside` 62 |
| `targeted_passing_option_event_id` | 0.81 |  |  |  | 2,729 distinct |
| `high_pass` | 0.68 | 0.27 |  |  | `False` 23,642, `True` 1,972 |
| `lead_to_shot` | 1.00 | 1.00 | 1.00 | 1.00 | `False` 86,611, `True` 7,750 |
| `lead_to_goal` | 1.00 | 1.00 | 1.00 | 1.00 | `False` 93,469, `True` 892 |
| `targeted` |  | 1.00 |  | 1.00 | `False` 39,598, `True` 18,608 |
| `received` |  | 1.00 |  | 1.00 | `False` 42,523, `True` 15,683 |
| `received_in_space` |  | 0.27 |  | 0.28 | `True` 12,808, `False` 3,194 |
| `possession_danger` |  |  | 1.00 |  | `False` 12,972, `True` 4,473 |
| `beaten_by_possession` |  |  | 1.00 |  | `False` 17,286, `True` 159 |
| `beaten_by_movement` |  |  | 1.00 |  | `False` 17,258, `True` 187 |
| `stop_possession_danger` |  |  | 1.00 |  | `False` 17,219, `True` 226 |
| `reduce_possession_danger` |  |  | 1.00 |  | `False` 16,856, `True` 589 |
| `force_backward` |  |  | 1.00 |  | `False` 16,424, `True` 1,021 |
| `distance_covered` | 1.00 | 1.00 | 1.00 | 1.00 | 3,999 distinct |
| `trajectory_angle` | 0.99 | 1.00 | 1.00 | 1.00 | 32,006 distinct |
| `trajectory_direction_id` | 0.99 | 1.00 | 1.00 | 1.00 | `1.0` 30,213, `2.0` 23,388, `4.0` 20,333, `3.0` 20,267 |
| `trajectory_direction` | 0.99 | 1.00 | 1.00 | 1.00 | `forward` 30,213, `backward` 23,388, `sideway_right` 20,333, `sideway_left` 20,267 |
| `in_to_out` | 0.52 | 1.00 |  | 1.00 | `False` 60,797, `True` 7,201 |
| `out_to_in` | 0.52 | 1.00 |  | 1.00 | `False` 65,033, `True` 2,965 |
| `speed_avg` | 0.96 | 0.81 | 0.99 | 0.98 | 2,917 distinct |
| `speed_avg_band_id` | 0.96 | 0.81 | 0.99 | 0.98 | `1.0` 55,193, `2.0` 20,496, `3.0` 7,170, `4.0` 1,279 |
| `speed_avg_band` | 0.96 | 0.81 | 0.99 | 0.98 | `jogging` 55,193, `running` 20,496, `hsr` 7,170, `sprinting` 1,279 |
| `location_to_player_in_possession_id_start` |  | 1.00 |  | 1.00 | `3.0` 30,005, `1.0` 18,104, `2.0` 10,097 |
| `location_to_player_in_possession_start` |  | 1.00 |  | 1.00 | `ahead` 30,005, `behind` 18,104, `same_line` 10,097 |
| `location_to_player_in_possession_id_end` |  | 1.00 |  | 1.00 | `3.0` 30,671, `1.0` 16,488, `2.0` 11,047 |
| `location_to_player_in_possession_end` |  | 1.00 |  | 1.00 | `ahead` 30,671, `behind` 16,488, `same_line` 11,047 |
| `distance_to_player_in_possession_start` |  | 1.00 |  | 1.00 | 4,825 distinct |
| `distance_to_player_in_possession_end` |  | 1.00 |  | 1.00 | 4,753 distinct |
| `player_in_possession_x_start` |  | 1.00 |  | 1.00 | 9,609 distinct |
| `player_in_possession_y_start` |  | 1.00 |  | 1.00 | 6,899 distinct |
| `player_in_possession_channel_id_start` |  | 1.00 |  | 1.00 | `3.0` 13,746, `1.0` 13,138, `5.0` 12,523, `4.0` 9,419, `2.0` 9,380 |
| `player_in_possession_channel_start` |  | 1.00 |  | 1.00 | `center` 13,746, `wide_left` 13,138, `wide_right` 12,523, `half_space_right` 9,419, `half_space_left` 9,380 |
| `player_in_possession_third_id_start` |  | 1.00 |  | 1.00 | `2.0` 27,876, `1.0` 16,505, `3.0` 13,825 |
| `player_in_possession_third_start` |  | 1.00 |  | 1.00 | `middle_third` 27,876, `defensive_third` 16,505, `attacking_third` 13,825 |
| `player_in_possession_penalty_area_start` |  | 1.00 |  | 1.00 | `False` 57,029, `True` 1,177 |
| `player_in_possession_x_end` |  | 1.00 |  | 1.00 | 9,675 distinct |
| `player_in_possession_y_end` |  | 1.00 |  | 1.00 | 6,895 distinct |
| `player_in_possession_channel_id_end` |  | 1.00 |  | 1.00 | `3.0` 13,518, `1.0` 13,111, `5.0` 12,507, `4.0` 9,560, `2.0` 9,510 |
| `player_in_possession_channel_end` |  | 1.00 |  | 1.00 | `center` 13,518, `wide_left` 13,111, `wide_right` 12,507, `half_space_right` 9,560, `half_space_left` 9,510 |
| `player_in_possession_third_id_end` |  | 1.00 |  | 1.00 | `2.0` 27,040, `1.0` 15,606, `3.0` 15,560 |
| `player_in_possession_third_end` |  | 1.00 |  | 1.00 | `middle_third` 27,040, `defensive_third` 15,606, `attacking_third` 15,560 |
| `player_in_possession_penalty_area_end` |  | 1.00 |  | 1.00 | `False` 56,398, `True` 1,808 |
| `passing_option_at_player_possession_start` |  | 1.00 |  | 1.00 | `True` 41,336, `False` 16,870 |
| `xloss_player_possession_start` |  |  | 0.97 |  | 512 distinct |
| `xloss_player_possession_end` |  |  | 0.97 |  | 545 distinct |
| `xloss_player_possession_max` |  |  | 0.97 |  | 548 distinct |
| `xshot_player_possession_start` |  |  | 0.97 |  | 505 distinct |
| `xshot_player_possession_end` |  |  | 0.97 |  | 594 distinct |
| `xshot_player_possession_max` |  |  | 0.97 |  | 688 distinct |
| `reception_difficulty_start` | 0.87 |  |  |  | `easy` 5,941, `medium` 3,986, `very_easy` 3,668, `hard` 2,188, `very_hard` 443 |
| `reception_difficulty_start_id` | 0.87 |  |  |  | `2.0` 5,941, `3.0` 3,986, `1.0` 3,668, `4.0` 2,188, `5.0` 443 |
| `time_to_impact_start` | 0.89 |  |  |  | `easy` 4,547, `very_easy` 4,212, `medium` 3,904, `hard` 2,560, `very_hard` 1,381 |
| `time_to_impact_start_id` | 0.89 |  |  |  | `2.0` 4,547, `1.0` 4,212, `3.0` 3,904, `4.0` 2,560, `5.0` 1,381 |
| `space_constraint_start` | 0.89 |  |  |  | `medium` 5,779, `very_easy` 4,149, `easy` 3,786, `hard` 2,362, `very_hard` 528 |
| `space_constraint_start_id` | 0.89 |  |  |  | `3.0` 5,779, `1.0` 4,149, `2.0` 3,786, `4.0` 2,362, `5.0` 528 |
| `passing_option_ease_start` | 0.89 |  |  |  | `very_easy` 5,173, `medium` 4,412, `easy` 3,394, `hard` 3,107, `very_hard` 518 |
| `passing_option_ease_start_id` | 0.89 |  |  |  | `1.0` 5,173, `3.0` 4,412, `2.0` 3,394, `4.0` 3,107, `5.0` 518 |
| `overall_pressure_start` | 0.89 |  |  |  | `no_pressure` 4,683, `medium_pressure` 4,390, `low_pressure` 3,442, `high_pressure` 3,384, `very_high_pressure` 705 |
| `overall_pressure_start_id` | 0.89 |  |  |  | `1.0` 4,683, `3.0` 4,390, `2.0` 3,442, `4.0` 3,384, `5.0` 705 |
| `time_to_impact_end` | 0.89 |  |  |  | `hard` 4,494, `medium` 4,082, `very_hard` 2,952, `very_easy` 2,639, `easy` 2,501 |
| `time_to_impact_end_id` | 0.89 |  |  |  | `4.0` 4,494, `3.0` 4,082, `5.0` 2,952, `1.0` 2,639, `2.0` 2,501 |
| `passing_option_ease_end` | 0.89 |  |  |  | `medium` 4,619, `easy` 4,353, `hard` 3,491, `very_easy` 3,392, `very_hard` 813 |
| `passing_option_ease_end_id` | 0.89 |  |  |  | `3.0` 4,619, `2.0` 4,353, `4.0` 3,491, `1.0` 3,392, `5.0` 813 |
| `overall_pressure_end` | 0.89 |  |  |  | `medium_pressure` 5,024, `high_pressure` 3,410, `no_pressure` 3,318, `low_pressure` 3,077, `very_high_pressure` 1,839 |
| `overall_pressure_end_id` | 0.89 |  |  |  | `3.0` 5,024, `4.0` 3,410, `1.0` 3,318, `2.0` 3,077, `5.0` 1,839 |
| `player_targeted_id` | 0.86 |  | 1.00 |  | 269 distinct |
| `player_targeted_name` | 0.86 |  | 1.00 |  | 269 distinct |
| `player_targeted_position_id` | 0.86 |  | 1.00 |  | 19 distinct |
| `player_targeted_position` | 0.86 |  | 1.00 |  | 19 distinct |
| `player_targeted_x_pass` | 0.86 |  |  |  | 7,443 distinct |
| `player_targeted_y_pass` | 0.86 |  |  |  | 6,197 distinct |
| `player_targeted_channel_pass_id` | 0.86 |  |  |  | `3.0` 4,617, `1.0` 3,022, `5.0` 2,923, `4.0` 2,751, `2.0` 2,749 |
| `player_targeted_channel_pass` | 0.86 |  |  |  | `center` 4,617, `wide_left` 3,022, `wide_right` 2,923, `half_space_right` 2,751, `half_space_left` 2,749 |
| `player_targeted_third_pass_id` | 0.86 |  |  |  | `2.0` 8,133, `3.0` 3,992, `1.0` 3,937 |
| `player_targeted_third_pass` | 0.86 |  |  |  | `middle_third` 8,133, `attacking_third` 3,992, `defensive_third` 3,937 |
| `player_targeted_penalty_area_pass` | 0.86 |  |  |  | `False` 15,389, `True` 673 |
| `player_targeted_x_reception` | 0.72 |  |  |  | 7,030 distinct |
| `player_targeted_y_reception` | 0.72 |  |  |  | 5,870 distinct |
| `player_targeted_channel_reception_id` | 0.72 |  |  |  | `3.0` 3,297, `1.0` 2,904, `5.0` 2,800, `4.0` 2,231, `2.0` 2,217 |
| `player_targeted_channel_reception` | 0.72 |  |  |  | `center` 3,297, `wide_left` 2,904, `wide_right` 2,800, `half_space_right` 2,231, `half_space_left` 2,217 |
| `player_targeted_third_reception_id` | 0.72 |  |  |  | `2.0` 6,571, `1.0` 3,706, `3.0` 3,172 |
| `player_targeted_third_reception` | 0.72 |  |  |  | `middle_third` 6,571, `defensive_third` 3,706, `attacking_third` 3,172 |
| `player_targeted_penalty_area_reception` | 0.72 |  |  |  | `False` 12,983, `True` 466 |
| `player_targeted_distance_to_goal_start` |  |  | 1.00 |  | 7,362 distinct |
| `player_targeted_distance_to_goal_end` |  |  | 1.00 |  | 6,991 distinct |
| `player_targeted_angle_to_goal_start` |  |  | 1.00 |  | 8,775 distinct |
| `player_targeted_angle_to_goal_end` |  |  | 1.00 |  | 8,090 distinct |
| `player_targeted_average_speed` |  |  | 0.98 |  | 2,549 distinct |
| `player_targeted_speed_avg_band_id` |  |  | 0.98 |  | `1.0` 13,109, `2.0` 2,639, `3.0` 1,147, `4.0` 258 |
| `player_targeted_speed_avg_band` |  |  | 0.98 |  | `jogging` 13,109, `running` 2,639, `hsr` 1,147, `sprinting` 258 |
| `speed_difference` |  |  | 0.97 |  | 2,924 distinct |
| `player_targeted_xpass_completion` | 0.81 |  |  |  | 4,559 distinct |
| `player_targeted_difficult_pass_target` | 0.81 |  |  |  | `False` 12,433, `True` 2,728 |
| `player_targeted_xthreat` | 0.81 |  |  |  | 916 distinct |
| `player_targeted_dangerous` | 0.81 |  |  |  | `False` 13,606, `True` 1,555 |
| `interplayer_distance` | 0.81 | 1.00 |  |  | 4,663 distinct |
| `interplayer_distance_range_id` | 0.81 | 1.00 |  |  | `1.0` 32,605, `2.0` 25,507, `3.0` 5,357 |
| `interplayer_distance_range` | 0.81 | 1.00 |  |  | `short` 32,605, `medium` 25,507, `long` 5,357 |
| `interplayer_distance_start` |  |  | 1.00 |  | 974 distinct |
| `interplayer_distance_end` |  |  | 1.00 |  | 887 distinct |
| `interplayer_distance_min` |  |  | 1.00 |  | 860 distinct |
| `interplayer_distance_start_physical` |  |  | 1.00 |  | 2,078 distinct |
| `close_at_player_possession_start` |  |  | 1.00 |  | `False` 16,711, `True` 734 |
| `interplayer_angle` | 0.81 | 1.00 |  |  | 25,678 distinct |
| `interplayer_direction_id` | 0.81 | 1.00 |  |  | `1.0` 18,459, `4.0` 17,440, `3.0` 17,264, `2.0` 10,306 |
| `interplayer_direction` | 0.81 | 1.00 |  |  | `forward` 18,459, `sideway_right` 17,440, `sideway_left` 17,264, `backward` 10,306 |
| `angle_of_engagement` |  |  | 1.00 |  | 12,631 distinct |
| `goal_side_start` |  |  | 1.00 |  | `True` 13,224, `False` 4,221 |
| `goal_side_end` |  |  | 1.00 |  | `True` 13,782, `False` 3,663 |
| `last_defensive_line_x_start` | 1.00 | 1.00 | 1.00 | 1.00 | 9,841 distinct |
| `last_defensive_line_x_end` | 1.00 | 1.00 | 1.00 | 1.00 | 9,806 distinct |
| `delta_to_last_defensive_line_start` | 1.00 | 1.00 | 1.00 | 1.00 | 6,058 distinct |
| `delta_to_last_defensive_line_end` | 1.00 | 1.00 | 1.00 | 1.00 | 5,943 distinct |
| `delta_to_last_defensive_line_gain` | 1.00 | 1.00 | 1.00 | 1.00 | 3,110 distinct |
| `last_defensive_line_height_start` | 1.00 | 1.00 | 1.00 | 1.00 | 6,527 distinct |
| `last_defensive_line_height_end` | 1.00 | 1.00 | 1.00 | 1.00 | 6,195 distinct |
| `last_defensive_line_height_gain` | 1.00 | 1.00 | 1.00 | 1.00 | 3,960 distinct |
| `inside_defensive_shape_start` | 1.00 | 1.00 |  | 1.00 | `False` 44,547, `True` 32,369 |
| `inside_defensive_shape_end` | 1.00 | 1.00 |  | 1.00 | `False` 46,112, `True` 30,804 |
| `n_teammates_ahead_end` | 1.00 |  | 1.00 |  | 11 distinct |
| `n_teammates_ahead_start` | 1.00 |  | 1.00 |  | 11 distinct |
| `n_player_targeted_opponents_ahead_start` |  |  | 1.00 |  | 11 distinct |
| `n_player_targeted_opponents_ahead_end` |  |  | 1.00 |  | 11 distinct |
| `n_player_targeted_teammates_ahead_start` |  |  | 1.00 |  | 11 distinct |
| `n_player_targeted_teammates_ahead_end` |  |  | 1.00 |  | 11 distinct |
| `n_player_targeted_teammates_within_5m_start` |  |  | 1.00 |  | `0.0` 14,901, `1.0` 2,134, `2.0` 333, `3.0` 68, `4.0` 7, `5.0` 1, `6.0` 1 |
| `n_player_targeted_teammates_within_5m_end` |  |  | 1.00 |  | `0.0` 14,235, `1.0` 2,738, `2.0` 389, `3.0` 69, `4.0` 14 |
| `n_player_targeted_opponents_within_5m_start` |  |  | 1.00 |  | `0.0` 8,639, `1.0` 5,524, `2.0` 2,476, `3.0` 669, `4.0` 118, `5.0` 13, `6.0` 5, `7.0` 1 |
| `n_player_targeted_opponents_within_5m_end` |  |  | 1.00 |  | `1.0` 8,206, `2.0` 5,250, `0.0` 1,810, `3.0` 1,728, `4.0` 382, `5.0` 64, `6.0` 5 |
| `separation_start` | 1.00 | 1.00 |  | 1.00 | 2,990 distinct |
| `separation_end` | 1.00 | 1.00 |  | 1.00 | 2,709 distinct |
| `separation_gain` | 1.00 | 1.00 |  | 1.00 | 2,370 distinct |
| `pass_distance` | 0.72 | 0.27 |  |  | 3,303 distinct |
| `pass_range_id` | 0.72 | 0.27 |  |  | `1.0` 13,505, `2.0` 11,029, `3.0` 1,870 |
| `pass_range` | 0.72 | 0.27 |  |  | `short` 13,505, `medium` 11,029, `long` 1,870 |
| `pass_angle` | 0.72 | 0.27 |  |  | 11,176 distinct |
| `pass_direction_id` | 0.72 | 0.27 |  |  | `3.0` 7,485, `4.0` 7,231, `1.0` 6,816, `2.0` 4,872 |
| `pass_direction` | 0.72 | 0.27 |  |  | `sideway_left` 7,485, `sideway_right` 7,231, `forward` 6,816, `backward` 4,872 |
| `pass_ahead` | 0.81 | 1.00 |  |  | `True` 31,934, `False` 31,535 |
| `passing_option_at_pass_moment` |  | 1.00 |  |  | `True` 34,811, `False` 13,497 |
| `dangerous` |  | 1.00 |  | 1.00 | `False` 49,033, `True` 9,173 |
| `difficult_pass_target` |  | 1.00 |  | 1.00 | `False` 45,315, `True` 12,891 |
| `xthreat` |  | 1.00 |  | 1.00 | 1,515 distinct |
| `xpass_completion` |  | 1.00 |  | 1.00 | 7,035 distinct |
| `passing_option_score` |  | 1.00 |  | 1.00 | 5,243 distinct |
| `predicted_passing_option` |  | 1.00 |  | 1.00 | `True` 56,495, `False` 1,711 |
| `peak_passing_option_frame` |  | 1.00 |  |  | 28,670 distinct |
| `n_simultaneous_passing_options` |  | 1.00 |  |  | 12 distinct |
| `organised_defense` | 0.81 | 1.00 |  |  | `True` 37,087, `False` 26,382 |
| `defensive_structure` | 0.50 | 0.57 |  |  | 17 distinct |
| `n_defensive_lines` | 0.50 | 0.57 |  |  | `3.0` 28,721, `2.0` 8,366 |
| `first_line_break` | 0.39 | 0.44 |  |  | `False` 22,249, `True` 6,223 |
| `first_line_break_type_id` |  | 0.10 |  |  | `2.0` 2,499, `1.0` 2,324 |
| `first_line_break_type` |  | 0.10 |  |  | `around` 2,499, `through` 2,324 |
| `second_last_line_break` | 0.50 | 0.57 |  |  | `False` 29,248, `True` 7,545 |
| `second_last_line_break_type_id` |  | 0.12 |  |  | `1.0` 3,291, `2.0` 2,643 |
| `second_last_line_break_type` |  | 0.12 |  |  | `through` 3,291, `around` 2,643 |
| `last_line_break` | 0.50 | 0.57 |  |  | `False` 35,047, `True` 1,746 |
| `last_line_break_type_id` |  | 0.03 |  |  | `1.0` 954, `2.0` 423 |
| `last_line_break_type` |  | 0.03 |  |  | `through` 954, `around` 423 |
| `furthest_line_break_id` | 0.13 | 0.18 |  |  | `2.0` 6,252, `1.0` 3,223, `3.0` 1,746 |
| `furthest_line_break` | 0.13 | 0.18 |  |  | `second_last` 6,252, `first` 3,223, `last` 1,746 |
| `furthest_line_break_type_id` | 0.13 | 0.18 |  |  | `1.0` 6,260, `2.0` 4,961 |
| `furthest_line_break_type` | 0.13 | 0.18 |  |  | `through` 6,260, `around` 4,961 |
| `n_opponents_ahead_player_in_possession_pass_moment` | 0.81 | 1.00 |  |  | 11 distinct |
| `n_opponents_ahead_pass_reception` | 0.81 | 1.00 |  |  | 11 distinct |
| `n_opponents_bypassed` | 0.81 | 1.00 |  |  | 21 distinct |
| `one_touch` | 1.00 |  |  |  | `False` 14,121, `True` 4,589 |
| `quick_pass` | 1.00 |  |  |  | `False` 15,392, `True` 3,318 |
| `carry` | 1.00 |  |  |  | `True` 9,792, `False` 8,918 |
| `forward_momentum` | 1.00 |  |  |  | `False` 18,405, `True` 305 |
| `is_header` | 1.00 |  |  |  | `False` 17,726, `True` 984 |
| `hand_pass` | 1.00 |  |  |  | `False` 18,575, `True` 135 |
| `initiate_give_and_go` | 1.00 |  |  |  | `False` 18,007, `True` 703 |
| `n_passing_options` | 1.00 |  |  |  | 14 distinct |
| `n_off_ball_runs` | 1.00 |  |  |  | `0.0` 12,045, `1.0` 4,271, `2.0` 1,699, `3.0` 563, `4.0` 121, `5.0` 10, `6.0` 1 |
| `n_passing_options_line_break` | 1.00 |  |  |  | 9 distinct |
| `n_passing_options_first_line_break` | 1.00 |  |  |  | `0.0` 16,750, `1.0` 1,523, `2.0` 368, `3.0` 63, `4.0` 5, `5.0` 1 |
| `n_passing_options_second_last_line_break` | 1.00 |  |  |  | `0.0` 15,238, `1.0` 2,337, `2.0` 874, `3.0` 211, `4.0` 37, `5.0` 10, `6.0` 3 |
| `n_passing_options_last_line_break` | 1.00 |  |  |  | `0.0` 17,498, `1.0` 1,060, `2.0` 141, `3.0` 9, `4.0` 2 |
| `n_passing_options_ahead` | 1.00 |  |  |  | 13 distinct |
| `n_passing_options_dangerous_difficult` | 1.00 |  |  |  | `0.0` 16,150, `1.0` 1,618, `2.0` 632, `3.0` 240, `4.0` 53, `5.0` 13, `6.0` 3, `7.0` 1 |
| `n_passing_options_dangerous_not_difficult` | 1.00 |  |  |  | `0.0` 17,163, `1.0` 1,009, `2.0` 382, `3.0` 123, `4.0` 18, `5.0` 10, `6.0` 4, `7.0` 1 |
| `n_passing_options_not_dangerous_not_difficult` | 1.00 |  |  |  | 12 distinct |
| `n_passing_options_not_dangerous_difficult` | 1.00 |  |  |  | `0.0` 14,558, `1.0` 2,865, `2.0` 969, `3.0` 248, `4.0` 55, `5.0` 10, `6.0` 5 |
| `n_passing_options_at_start` | 0.73 |  |  |  | `2.0` 5,292, `1.0` 3,715, `3.0` 2,780, `0.0` 961, `4.0` 737, `5.0` 150, `6.0` 22, `7.0` 3 |
| `n_passing_options_at_end` | 0.73 |  |  |  | 9 distinct |
| `n_passing_options_ahead_at_start` | 0.73 |  |  |  | `1.0` 5,148, `0.0` 4,703, `2.0` 2,851, `3.0` 759, `4.0` 165, `5.0` 27, `6.0` 5, `7.0` 2 |
| `n_passing_options_ahead_at_end` | 0.73 |  |  |  | 13 distinct |
| `n_simultaneous_runs` |  |  |  | 1.00 | `0.0` 4,511, `1.0` 3,378, `2.0` 1,536, `3.0` 428, `4.0` 43, `5.0` 2 |
| `give_and_go` |  |  |  | 1.00 | `False` 9,195, `True` 703 |
| `intended_run_behind` |  |  |  | 0.08 | `True` 583, `False` 166 |
| `push_defensive_line` |  |  |  | 0.08 | `False` 466, `True` 283 |
| `break_defensive_line` |  |  |  | 0.08 | `False` 583, `True` 166 |
| `passing_option_at_start` |  |  |  | 1.00 | `True` 7,648, `False` 2,250 |
| `n_opponents_ahead_end` | 1.00 |  |  | 1.00 | 11 distinct |
| `n_opponents_ahead_start` | 1.00 |  |  | 1.00 | 11 distinct |
| `n_opponents_overtaken` | 1.00 |  |  | 1.00 | 21 distinct |
| `affected_line_breaking_passing_option_id` |  |  | 0.08 |  | 1,027 distinct |
| `affected_line_break_id` |  |  | 0.08 |  | `2.0` 756, `1.0` 457, `3.0` 133 |
| `affected_line_break` |  |  | 0.08 |  | `second_last` 756, `first` 457, `last` 133 |
| `affected_line_breaking_passing_option_attempted` |  |  | 0.08 |  | `False` 756, `True` 590 |
| `affected_line_breaking_passing_option_xthreat` |  |  | 0.08 |  | 266 distinct |
| `affected_line_breaking_passing_option_dangerous` |  |  | 0.08 |  | `False` 1,230, `True` 116 |
| `affected_line_breaking_passing_option_run_subtype_id` |  |  | 0.02 |  | 9 distinct |
| `affected_line_breaking_passing_option_run_subtype` |  |  | 0.02 |  | 9 distinct |
| `pressing_chain` |  |  | 1.00 |  | `False` 11,483, `True` 5,962 |
| `pressing_chain_length` |  |  | 0.34 |  | 12 distinct |
| `pressing_chain_end_type_id` |  |  | 0.13 |  | `1.0` 1,896, `2.0` 456 |
| `pressing_chain_end_type` |  |  | 0.13 |  | `regain` 1,896, `disruption` 456 |
| `pressing_chain_index` |  |  | 0.34 |  | 104 distinct |
| `index_in_pressing_chain` |  |  | 0.34 |  | 15 distinct |
| `simultaneous_defensive_engagement_same_target` |  |  | 1.00 |  | `False` 9,779, `True` 7,666 |
| `simultaneous_defensive_engagement_same_target_rank` |  |  | 0.44 |  | `2.0` 3,588, `1.0` 3,429, `3.0` 586, `4.0` 58, `5.0` 5 |
| `consecutive_on_ball_engagements` |  |  | 1.00 |  | `False` 14,419, `True` 3,026 |
| `is_player_possession_start_matched` | 1.00 | 1.00 | 1.00 | 1.00 | `True` 92,795, `False` 1,566 |
| `is_player_possession_end_matched` | 1.00 | 1.00 | 1.00 | 1.00 | `True` 92,449, `False` 1,912 |
| `is_previous_pass_matched` | 1.00 |  | 1.00 |  | `True` 35,192, `False` 943 |
| `is_pass_reception_matched` | 0.84 | 0.27 | 0.77 | 0.28 | `True` 44,030, `False` 776 |
| `fully_extrapolated` | 1.00 | 1.00 |  |  | `False` 59,344, `True` 7,674 |
| `possession_epv_for_start` | 0.97 |  |  |  | 980 distinct |
| `possession_epv_for_end` | 0.96 |  |  |  | 1,035 distinct |
| `possession_epv_against_start` | 0.97 |  |  |  | 524 distinct |
| `possession_epv_against_end` | 0.96 |  |  |  | 382 distinct |
| `pass_reception_epv_for` | 0.82 |  |  |  | 938 distinct |
| `pass_reception_epv_against` | 0.82 |  |  |  | 399 distinct |
| `possession_epv_total` | 0.96 |  |  |  | 974 distinct |
| `pass_epv_total` | 0.80 |  |  |  | 1,070 distinct |
| `possession_epv_delta_for` | 0.96 |  |  |  | 896 distinct |
| `possession_epv_delta_against` | 0.96 |  |  |  | 366 distinct |
| `pass_epv_delta_for` | 0.80 |  |  |  | 972 distinct |
| `pass_epv_delta_against` | 0.80 |  |  |  | 386 distinct |

## Phases of play

8,834 phases and 44 columns.

| column | filled | values |
|---|---|---|
| `index` | 1.00 | 490 distinct |
| `match_id` | 1.00 | 20 distinct |
| `frame_start` | 1.00 | 8,289 distinct |
| `frame_end` | 1.00 | 8,264 distinct |
| `time_start` | 1.00 | 8,192 distinct |
| `time_end` | 1.00 | 8,207 distinct |
| `minute_start` | 1.00 | 52 distinct |
| `second_start` | 1.00 | 60 distinct |
| `duration` | 1.00 | 383 distinct |
| `period` | 1.00 | `1` 4,492, `2` 4,342 |
| `attacking_side_id` | 1.00 | `1` 4,423, `2` 4,411 |
| `team_in_possession_id` | 1.00 | 13 distinct |
| `attacking_side` | 1.00 | `left_to_right` 4,423, `right_to_left` 4,411 |
| `team_in_possession_shortname` | 1.00 | 13 distinct |
| `n_player_possessions_in_phase` | 1.00 | 21 distinct |
| `team_possession_loss_in_phase` | 1.00 | `False` 4,848, `True` 3,986 |
| `team_possession_lead_to_goal` | 1.00 | `False` 8,740, `True` 94 |
| `team_possession_lead_to_shot` | 1.00 | `False` 7,970, `True` 864 |
| `team_in_possession_phase_type` | 1.00 | `create` 2,880, `chaotic` 1,802, `finish` 1,623, `build_up` 1,196, `direct` 677, `set_play` 360, `transition` 185, `quick_break` 111 |
| `team_in_possession_phase_type_id` | 1.00 | `1` 2,880, `5` 1,802, `2` 1,623, `0` 1,196, `6` 677, `7` 360, `4` 185, `3` 111 |
| `team_out_of_possession_phase_type` | 1.00 | `medium_block` 2,880, `chaotic` 1,802, `low_block` 1,623, `high_block` 1,196, `defending_direct` 677, `defending_set_play` 360, `defending_transition` 185, `defending_quick_break` 111 |
| `team_out_of_possession_phase_type_id` | 1.00 | `9` 2,880, `5` 1,802, `8` 1,623, `10` 1,196, `15` 677, `13` 360, `11` 185, `12` 111 |
| `x_start` | 0.96 | 4,857 distinct |
| `y_start` | 0.96 | 4,936 distinct |
| `channel_id_start` | 1.00 | `1` 2,137, `5` 2,095, `3` 1,829, `2` 1,572, `4` 1,201 |
| `channel_start` | 1.00 | `wide_left` 2,137, `wide_right` 2,095, `center` 1,829, `half_space_left` 1,572, `half_space_right` 1,201 |
| `third_id_start` | 1.00 | `2` 3,775, `1` 3,536, `3` 1,523 |
| `third_start` | 1.00 | `middle_third` 3,775, `defensive_third` 3,536, `attacking_third` 1,523 |
| `penalty_area_start` | 1.00 | `False` 8,779, `True` 55 |
| `x_end` | 0.99 | 5,088 distinct |
| `y_end` | 0.99 | 5,021 distinct |
| `channel_id_end` | 1.00 | `1` 2,077, `3` 2,022, `5` 2,012, `2` 1,423, `4` 1,300 |
| `channel_end` | 1.00 | `wide_left` 2,077, `center` 2,022, `wide_right` 2,012, `half_space_left` 1,423, `half_space_right` 1,300 |
| `third_id_end` | 1.00 | `2` 3,504, `3` 2,896, `1` 2,434 |
| `third_end` | 1.00 | `middle_third` 3,504, `attacking_third` 2,896, `defensive_third` 2,434 |
| `penalty_area_end` | 1.00 | `False` 7,938, `True` 896 |
| `team_in_possession_width_start` | 0.96 | 3,781 distinct |
| `team_in_possession_width_end` | 0.99 | 3,714 distinct |
| `team_in_possession_length_start` | 0.96 | 3,503 distinct |
| `team_in_possession_length_end` | 0.99 | 3,632 distinct |
| `team_out_of_possession_width_start` | 0.96 | 3,115 distinct |
| `team_out_of_possession_width_end` | 0.99 | 2,838 distinct |
| `team_out_of_possession_length_start` | 0.96 | 4,121 distinct |
| `team_out_of_possession_length_end` | 0.99 | 4,124 distinct |

## Tracking, one frame

Keys of the first frame that carries players, in the JSONL.

`frame`, `timestamp`, `period`, `ball_data.x`, `ball_data.y`, `ball_data.z`, `ball_data.is_detected`, `possession.player_id`, `possession.group`, `image_corners_projection.x_top_left`, `image_corners_projection.y_top_left`, `image_corners_projection.x_bottom_left`, `image_corners_projection.y_bottom_left`, `image_corners_projection.x_bottom_right`, `image_corners_projection.y_bottom_right`, `image_corners_projection.x_top_right`, `image_corners_projection.y_top_right`, `player_data[].x`, `player_data[].y`, `player_data[].player_id`, `player_data[].is_detected`

## Match sheet

Keys of `match.json`; `players[]` shows the first player's.

`id`, `home_team_score`, `away_team_score`, `date_time`, `stadium.id`, `stadium.name`, `stadium.city`, `stadium.capacity`, `home_team.id`, `home_team.name`, `home_team.short_name`, `home_team.acronym`, `home_team_kit.id`, `home_team_kit.team_id`, `home_team_kit.season.id`, `home_team_kit.season.start_year`, `home_team_kit.season.end_year`, `home_team_kit.season.name`, `home_team_kit.name`, `home_team_kit.jersey_color`, `home_team_kit.number_color`, `away_team.id`, `away_team.name`, `away_team.short_name`, `away_team.acronym`, `away_team_kit.id`, `away_team_kit.team_id`, `away_team_kit.season.id`, `away_team_kit.season.start_year`, `away_team_kit.season.end_year`, `away_team_kit.season.name`, `away_team_kit.name`, `away_team_kit.jersey_color`, `away_team_kit.number_color`, `home_team_coach`, `away_team_coach`, `home_team_playing_time.minutes_tip`, `home_team_playing_time.minutes_otip`, `away_team_playing_time.minutes_tip`, `away_team_playing_time.minutes_otip`, `competition_edition.id`, `competition_edition.competition.id`, `competition_edition.competition.area`, `competition_edition.competition.name`, `competition_edition.competition.gender`, `competition_edition.competition.age_group`, `competition_edition.season.id`, `competition_edition.season.start_year`, `competition_edition.season.end_year`, `competition_edition.season.name`, `competition_edition.name`, `match_periods[].period`, `match_periods[].name`, `match_periods[].start_frame`, `match_periods[].end_frame`, `match_periods[].duration_frames`, `match_periods[].duration_minutes`, `competition_round.id`, `competition_round.name`, `competition_round.round_number`, `competition_round.potential_overtime`, `referees`, `players[].player_role.id`, `players[].player_role.position_group`, `players[].player_role.name`, `players[].player_role.acronym`, `players[].start_time`, `players[].end_time`, `players[].number`, `players[].yellow_card`, `players[].red_card`, `players[].injured`, `players[].goal`, `players[].own_goal`, `players[].playing_time.total.minutes_tip`, `players[].playing_time.total.minutes_otip`, `players[].playing_time.total.minutes_played`, `players[].playing_time.total.minutes_played_regular_time`, `players[].playing_time.total.start_frame`, `players[].playing_time.total.end_frame`, `players[].playing_time.by_period[].name`, `players[].playing_time.by_period[].minutes_tip`, `players[].playing_time.by_period[].minutes_otip`, `players[].playing_time.by_period[].minutes_played`, `players[].playing_time.by_period[].start_frame`, `players[].playing_time.by_period[].end_frame`, `players[].playing_time.sequences[].period`, `players[].playing_time.sequences[].start_frame`, `players[].playing_time.sequences[].end_frame`, `players[].team_player_id`, `players[].team_id`, `players[].id`, `players[].first_name`, `players[].last_name`, `players[].short_name`, `players[].birthday`, `players[].trackable_object`, `players[].gender`, `players[].last_modified`, `status`, `home_team_side`, `ball.trackable_object`, `pitch_length`, `pitch_width`

## Season aggregates, `physical`

65 columns: `player_name`, `player_short_name`, `player_id`, `player_birthdate`, `team_name`, `team_id`, `competition_name`, `competition_id`, `season_name`, `season_id`, `position_group`, `minutes_full_all`, `minutes_full_tip`, `minutes_full_otip`, `count_match`, `count_match_failed`, `total_distance_full_all`, `total_metersperminute_full_all`, `running_distance_full_all`, `hsr_distance_full_all`, `hsr_count_full_all`, `sprint_distance_full_all`, `sprint_count_full_all`, `hi_distance_full_all`, `hi_count_full_all`, `medaccel_count_full_all`, `highaccel_count_full_all`, `meddecel_count_full_all`, `highdecel_count_full_all`, `explacceltohsr_count_full_all`, `timetohsr_top3`, `explacceltosprint_count_full_all`, `timetosprint_top3`, `psv99`, `psv99_top5`, `total_distance_full_tip`, `total_metersperminute_full_tip`, `running_distance_full_tip`, `hsr_distance_full_tip`, `hsr_count_full_tip`, `sprint_distance_full_tip`, `sprint_count_full_tip`, `hi_distance_full_tip`, `hi_count_full_tip`, `medaccel_count_full_tip`, `highaccel_count_full_tip`, `meddecel_count_full_tip`, `highdecel_count_full_tip`, `explacceltohsr_count_full_tip`, `explacceltosprint_count_full_tip`, `total_distance_full_otip`, `total_metersperminute_full_otip`, `running_distance_full_otip`, `hsr_distance_full_otip`, `hsr_count_full_otip`, `sprint_distance_full_otip`, `sprint_count_full_otip`, `hi_distance_full_otip`, `hi_count_full_otip`, `medaccel_count_full_otip`, `highaccel_count_full_otip`, `meddecel_count_full_otip`, `highdecel_count_full_otip`, `explacceltohsr_count_full_otip`, `explacceltosprint_count_full_otip`

## Season aggregates, `obr`

130 columns: `competition_edition_id`, `competition_id`, `competition_name`, `season_id`, `season_name`, `player_id`, `player_name`, `player_short_name`, `player_birthdate`, `team_id`, `team_name`, `position_group`, `minutes`, `minutes_tip`, `minutes_otip`, `performance_count`, `performance_included_count`, `performance_failed_count`, `offballrun_count_total`, `offballrun_count_p30tip`, `behindrun_count_p30tip`, `comingshortrun_count_p30tip`, `crossreceiverrun_count_p30tip`, `droppingoffrun_count_p30tip`, `overlaprun_count_p30tip`, `pullinghalfspacerun_count_p30tip`, `pullingwiderun_count_p30tip`, `aheadoftheballrun_count_p30tip`, `supportrun_count_p30tip`, `underlaprun_count_p30tip`, `offballrun_count_shotwithin10s_p30tip`, `behindrun_count_shotwithin10s_p30tip`, `comingshortrun_count_shotwithin10s_p30tip`, `crossreceiverrun_count_shotwithin10s_p30tip`, `droppingoffrun_count_shotwithin10s_p30tip`, `overlaprun_count_shotwithin10s_p30tip`, `pullinghalfspacerun_count_shotwithin10s_p30tip`, `pullingwiderun_count_shotwithin10s_p30tip`, `aheadoftheballrun_count_shotwithin10s_p30tip`, `supportrun_count_shotwithin10s_p30tip`, `underlaprun_count_shotwithin10s_p30tip`, `offballrun_count_goalwithin10s_p30tip`, `behindrun_count_goalwithin10s_p30tip`, `comingshortrun_count_goalwithin10s_p30tip`, `crossreceiverrun_count_goalwithin10s_p30tip`, `droppingoffrun_count_goalwithin10s_p30tip`, `overlaprun_count_goalwithin10s_p30tip`, `pullinghalfspacerun_count_goalwithin10s_p30tip`, `pullingwiderun_count_goalwithin10s_p30tip`, `aheadoftheballrun_count_goalwithin10s_p30tip`, `supportrun_count_goalwithin10s_p30tip`, `underlaprun_count_goalwithin10s_p30tip`, `offballrun_count_targeted_p30tip`, `behindrun_count_targeted_p30tip`, `comingshortrun_count_targeted_p30tip`, `crossreceiverrun_count_targeted_p30tip`, `droppingoffrun_count_targeted_p30tip`, `overlaprun_count_targeted_p30tip`, `pullinghalfspacerun_count_targeted_p30tip`, `pullingwiderun_count_targeted_p30tip`, `aheadoftheballrun_count_targeted_p30tip`, `supportrun_count_targeted_p30tip`, `underlaprun_count_targeted_p30tip`, `offballrun_count_received_p30tip`, `behindrun_count_received_p30tip`, `comingshortrun_count_received_p30tip`, `crossreceiverrun_count_received_p30tip`, `droppingoffrun_count_received_p30tip`, `overlaprun_count_received_p30tip`, `pullinghalfspacerun_count_received_p30tip`, `pullingwiderun_count_received_p30tip`, `aheadoftheballrun_count_received_p30tip`, `supportrun_count_received_p30tip`, `underlaprun_count_received_p30tip`, `offballrun_avgdistance`, `behindrun_avgdistance`, `comingshortrun_avgdistance`, `crossreceiverrun_avgdistance`, `droppingoffrun_avgdistance`, `overlaprun_avgdistance`, `pullinghalfspacerun_avgdistance`, `pullingwiderun_avgdistance`, `aheadoftheballrun_avgdistance`, `supportrun_avgdistance`, `underlaprun_avgdistance`, `offballrun_count_abovehsr_p30tip`, `behindrun_count_abovehsr_p30tip`, `comingshortrun_count_abovehsr_p30tip`, `crossreceiverrun_count_abovehsr_p30tip`, `droppingoffrun_count_abovehsr_p30tip`, `overlaprun_count_abovehsr_p30tip`, `pullinghalfspacerun_count_abovehsr_p30tip`, `pullingwiderun_count_abovehsr_p30tip`, `aheadoftheballrun_count_abovehsr_p30tip`, `supportrun_count_abovehsr_p30tip`, `underlaprun_count_abovehsr_p30tip`, `offballrun_count_penaltyarea_p30tip`, `offballrun_count_dangerous_p30tip`, `behindrun_count_dangerous_p30tip`, `comingshortrun_count_dangerous_p30tip`, `crossreceiverrun_count_dangerous_p30tip`, `droppingoffrun_count_dangerous_p30tip`, `overlaprun_count_dangerous_p30tip`, `pullinghalfspacerun_count_dangerous_p30tip`, `pullingwiderun_count_dangerous_p30tip`, `aheadoftheballrun_count_dangerous_p30tip`, `supportrun_count_dangerous_p30tip`, `underlaprun_count_dangerous_p30tip`, `offballrun_count_dangerous_targeted_p30tip`, `behindrun_count_dangerous_targeted_p30tip`, `comingshortrun_count_dangerous_targeted_p30tip`, `crossreceiverrun_count_dangerous_targeted_p30tip`, `droppingoffrun_count_dangerous_targeted_p30tip`, `overlaprun_count_dangerous_targeted_p30tip`, `pullinghalfspacerun_count_dangerous_targeted_p30tip`, `pullingwiderun_count_dangerous_targeted_p30tip`, `aheadoftheballrun_count_dangerous_targeted_p30tip`, `supportrun_count_dangerous_targeted_p30tip`, `underlaprun_count_dangerous_targeted_p30tip`, `offballrun_count_dangerous_received_p30tip`, `behindrun_count_dangerous_received_p30tip`, `comingshortrun_count_dangerous_received_p30tip`, `crossreceiverrun_count_dangerous_received_p30tip`, `droppingoffrun_count_dangerous_received_p30tip`, `overlaprun_count_dangerous_received_p30tip`, `pullinghalfspacerun_count_dangerous_received_p30tip`, `pullingwiderun_count_dangerous_received_p30tip`, `aheadoftheballrun_count_dangerous_received_p30tip`, `supportrun_count_dangerous_received_p30tip`, `underlaprun_count_dangerous_received_p30tip`

## Season aggregates, `passing`

48 columns: `competition_edition_id`, `competition_id`, `competition_name`, `season_id`, `season_name`, `player_id`, `player_name`, `player_short_name`, `player_birthdate`, `team_id`, `team_name`, `position_group`, `minutes`, `minutes_tip`, `minutes_otip`, `performance_count`, `performance_included_count`, `performance_failed_count`, `passopportunity_count_total`, `passopportunity_count_p30tip`, `pass_count_goalwithin10s_p30tip`, `pass_count_shotwithin10s_p30tip`, `pass_count_attempted_total`, `pass_count_attempted_p30tip`, `pass_count_completed_p30tip`, `pass_pct_completed`, `pass_avgxpass_attempted`, `pass_avgdistance`, `pass_count_longrange_attempted_p30tip`, `pass_count_onetouch_attempted_p30tip`, `pass_count_quickpass_attempted_p30tip`, `pass_count_onetouch_dangerous_attempted_p30tip`, `pass_count_quickpass_dangerous_attempted_p30tip`, `passopportunity_count_linebreak_p30tip`, `pass_count_linebreak_attempted_p30tip`, `pass_count_linebreak_completed_p30tip`, `passopportunity_count_torun_p30tip`, `pass_count_torun_attempted_p30tip`, `pass_count_torun_completed_p30tip`, `pass_pct_torun_completed`, `pass_avgxpass_torun_attempted`, `pass_count_torun_shotwithin10s_p30tip`, `pass_count_torun_goalwithin10s_p30tip`, `passopportunity_count_dangerous_p30tip`, `pass_count_dangerous_attempted_p30tip`, `pass_pct_dangerous_completed`, `pass_count_dangerous_completed_p30tip`, `pass_count_difficultpass_attempted_p30tip`
