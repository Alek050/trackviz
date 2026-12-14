"""What the package assumes of the open data, as assertions: how many matches and files a release
holds, how its tracking, events, phases and pose behave, and what the layers read of them.

They run against data/ and skip when it isn't there. They pin the release the package was built on,
so if SkillCorner re-publishes and something in here fails, the data has changed and not the
package: the failure names the assumption the new release breaks, and the code that leans on it is
checked before the assertion moves to the new release.
"""
import csv
import functools
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pajson
import pytest
from conftest import DATA_DIR, requires_data

from trackviz import pose
from trackviz.io import skillcorner as sc

MATCHES = DATA_DIR / "matches"
OPTION_VALUES = ("xthreat", "xpass_completion", "passing_option_score")
# What a layer of the provider's reads of its files: the rows (an event type, or the phases), and
# for each column the least share of those rows that fills it in any match of this release, to two
# decimals, a key for each kind of row a layer reads. A break's type is filled only where the option
# breaks that line; the lines themselves come from the structure `defensive_lines` reads.
LAYER_READS = {
    "last_line": ("player_possession", {
        "last_defensive_line_x_start": 0.99, "last_defensive_line_x_end": 0.99,
        "last_defensive_line_height_start": 0.99, "last_defensive_line_height_end": 0.99}),
    "defensive_lines": ("player_possession", {"organised_defense": 0.75,
                                              "defensive_structure": 0.29}),
    "pass_lines": ("passing_option", {
        "last_line_break": 0.33, "second_last_line_break": 0.33, "first_line_break": 0.26,
        "last_line_break_type": 0.02, "second_last_line_break_type": 0.08,
        "first_line_break_type": 0.06}),
    "runs": ("off_ball_run", {"event_subtype": 1.0, "xthreat": 1.0, "xpass_completion": 1.0}),
    "phases": ("phases", {"team_in_possession_phase_type": 1.0,
                          "team_out_of_possession_phase_type": 1.0, "x_start": 0.94,
                          "y_start": 0.94}),
    "move_map": ("player_possession", {
        "first_player_possession_in_team_possession": 1.0,
        "last_player_possession_in_team_possession": 1.0, "end_type": 1.0, "carry": 1.0,
        "x_start": 0.99, "y_start": 0.99, "x_end": 0.99, "y_end": 0.99,
        "player_targeted_x_reception": 0.64, "player_targeted_x_pass": 0.81}),
    # an event of the move, `move_map(event=)`, by the possession the provider ties it to
    **{f"move_map, {kind}": (kind, {"associated_player_possession_event_id": 1.0})
       for kind in ("off_ball_run", "passing_option", "on_ball_engagement")},
    "run_map": ("off_ball_run", {"event_subtype": 1.0}),
    "line_break_map": ("player_possession", {
        "furthest_line_break": 0.08, "pass_outcome": 0.81, "player_targeted_x_reception": 0.64,
        "player_targeted_x_pass": 0.81}),
    "press_map": ("on_ball_engagement", {"event_subtype": 1.0, "x_start": 1.0, "y_start": 1.0}),
    "zone_map": ("player_possession", {"x_start": 0.99, "y_start": 0.99}),
}


@functools.cache
def _header(mid) -> list[str]:
    with (MATCHES / str(mid) / f"{mid}_dynamic_events.csv").open(encoding="utf-8") as fh:
        return next(csv.reader(fh))


@functools.cache
def _events(mid) -> list[dict]:
    """Read once per session; two tests walk all twenty matches."""
    with (MATCHES / str(mid) / f"{mid}_dynamic_events.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@functools.cache
def _phases(mid) -> list[dict]:
    with (MATCHES / str(mid) / f"{mid}_phases_of_play.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@requires_data
def test_twenty_matches_not_the_ten_the_readme_claims():
    ids = {p.name for p in MATCHES.iterdir() if p.is_dir()}
    assert len(ids) == 20
    assert len(json.loads((DATA_DIR / "matches.json").read_text(encoding="utf-8"))) == 20


@requires_data
@pytest.mark.parametrize("suffix", ["match.json", "tracking_extrapolated.jsonl",
                                    "dynamic_events.csv", "phases_of_play.csv"])
def test_every_match_has_its_four_files(suffix):
    for d in (p for p in MATCHES.iterdir() if p.is_dir()):
        assert (d / f"{d.name}_{suffix}").exists(), f"{d.name} missing {suffix}"


@requires_data
def test_every_match_ships_the_same_dynamic_events_columns_epv_included():
    headers = {mid: frozenset(_header(mid)) for mid in sc.match_ids()}
    assert len(set(headers.values())) == 1
    assert any(c.startswith("possession_epv") for c in next(iter(headers.values())))


@requires_data
def test_both_pose_matches_carry_epv():
    for mid in pose.matches():
        assert any(c.startswith("possession_epv") for c in _header(mid))


@requires_data
def test_pitch_size_varies_so_x_needs_normalising():
    sizes = {(m.pitch_length, m.pitch_width) for m in map(sc.read_match, sc.match_ids())}
    assert sizes == {(104.0, 68.0), (105.0, 68.0), (106.0, 68.0)}


@requires_data
def test_every_match_tracks_22_players_or_none_on_a_steady_clock_inside_the_sheets_frames():
    """The frames, the clock and the sheet, match by match: a frame with a period carries the 22
    players and the ball or nothing; the clock steps 0.1 s with no frame missing and starts the
    halves at 0:00 and 45:00; and no tracked player-frame falls outside the sheet's frames on the
    pitch, null only for the substitutes who never came on."""
    never_on = 0
    for mid in sc.match_ids():
        match = sc.read_match(mid)
        frames, players = sc.read_tracking(mid, match=match)
        per_frame = players.groupby("frame_id").size()
        tracked = frames.frame_id.isin(per_frame.index)
        assert set(per_frame) == {22} and tracked.sum() == len(per_frame), mid
        ball = frames[["ball_x", "ball_y", "ball_z"]].notna()
        assert ball[tracked].all().all() and not ball[~tracked].any().any(), mid
        by_period = frames.groupby("period")
        assert by_period.clock_s.min().to_dict() == {1: 0, 2: 45 * 60}, mid
        assert np.allclose(by_period.clock_s.diff().dropna(), 1 / sc.FPS), mid
        assert (by_period.frame_id.diff().dropna() == 1).all(), mid
        span = match.roster.set_index("player_id").reindex(players.player_id)
        frame = players.frame_id.to_numpy()
        inside = ((frame >= span.start_frame.to_numpy(float, na_value=np.nan))
                  & (frame <= span.end_frame.to_numpy(float, na_value=np.nan)))
        assert inside.all(), mid
        never_on += int(match.roster.start_frame.isna().sum())
    assert never_on == 96


@requires_data
def test_null_period_frames_carry_no_player_nor_ball():
    """Frames with no period are pre-match, half-time and post-match video: dropping them loses
    nothing, and five matches carry more than 11,000 each."""
    schema = pa.schema([("period", pa.int64()), ("ball_data", pa.struct([("x", pa.float64())])),
                        ("player_data", pa.list_(pa.struct([("player_id", pa.int64())])))])
    options = pajson.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore")
    over = 0
    for mid in sc.match_ids():
        t = pajson.read_json(sc.match_file(mid, "tracking_extrapolated.jsonl"),
                             parse_options=options)
        t = t.filter(pc.is_null(t["period"]))
        assert not pc.any(pc.greater(pc.list_value_length(t["player_data"]), 0)).as_py(), mid
        assert not pc.any(pc.is_valid(pc.struct_field(t["ball_data"], "x"))).as_py(), mid
        over += t.num_rows > 11_000
    assert over == 5


@requires_data
def test_body_pose_archives_match_their_manifest():
    man = json.loads((DATA_DIR / "bodypose" / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel, spec in man["files"].items():
        f = DATA_DIR / "bodypose" / rel
        if not f.exists():
            pytest.skip(f"{rel} not downloaded")
        assert f.stat().st_size == spec["size_bytes"]
        digest = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                digest.update(block)
        assert digest.hexdigest() == spec["sha256"], f"{rel} is not the archive the manifest pins"


@requires_data
def test_the_pose_sample_lists_players_off_the_pitch_frozen_and_never_resolved():
    """The pose file lists players off the pitch: the ten of its sample outside the tracking's 22
    never move nor get a joint."""
    folder = DATA_DIR / "bodypose"
    sample = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["sample"]
    with gzip.open(folder / sample["file"], "rt", encoding="utf-8") as fh:
        rows = pd.DataFrame([(p["player_id"], p["x"], p["y"], p["joints"] is not None)
                             for line in fh for p in json.loads(line)["player_data"]],
                            columns=["player_id", "x", "y", "resolved"])
    _, tracked = sc.read_tracking(sample["match_id"])
    span = tracked.frame_id.between(sample["tracking_frame_start"], sample["tracking_frame_end"])
    off = rows[~rows.player_id.isin(tracked[span].player_id)]
    assert off.player_id.nunique() == 10 and not off.resolved.any()
    assert (off.groupby("player_id")[["x", "y"]].nunique() == 1).all().all()


@requires_data
def test_season_aggregates_are_per_player_team_and_position_group():
    for kind in ("obr", "passing", "physical"):
        f = DATA_DIR / "aggregates" / f"aus1league_{kind}aggregates_20242025.csv"
        with f.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        grain = {(r["player_id"], r["team_id"], r["position_group"]) for r in rows}
        pairs = {(r["player_id"], r["team_id"]) for r in rows}
        assert len(grain) == len(rows) > len(pairs), kind


@requires_data
def test_event_coordinates_land_on_the_tracking_once_unmirrored():
    """The events of a team attacking right to left carry both coordinates negated,
    read on 1874553, named so that more matches leave it reading the same one."""
    mid = 1874553
    _, players = sc.read_tracking(mid)
    ev = sc.read_events(mid, columns=["event_type", "player_id", "frame_end", "x_end", "y_end",
                                      "attacking_side"])
    pp = ev[ev.event_type == "player_possession"].dropna(subset=["x_end", "y_end"])
    at = players.set_index(["frame_id", "player_id"])[["x", "y"]].reindex(
        pd.MultiIndex.from_arrays([pp.frame_end, pp.player_id])).to_numpy()
    sign = np.where(pp.attacking_side == "left_to_right", 1.0, -1.0)[:, None]
    gap = np.hypot(*(sign * at - pp[["x_end", "y_end"]].to_numpy()).T)
    gap = gap[~np.isnan(gap)]
    assert len(gap) > 500
    assert np.median(gap) < 0.1 and np.percentile(gap, 90) < 1.0


@requires_data
def test_attacking_side_is_the_direction_of_the_rows_own_team():
    """An on-ball engagement is mirrored for the engaging team, not the carrier's."""
    flip = {"left_to_right": "right_to_left", "right_to_left": "left_to_right"}
    for mid in sc.match_ids():
        match = sc.read_match(mid)
        home = match.team_ids["home"]
        side = dict(enumerate(match.play_direction, start=1))
        ev = sc.read_events(mid, columns=["team_id", "period", "attacking_side"])
        own = [side[p] if t == home else flip[side[p]] for t, p in zip(ev.team_id, ev.period)]
        assert list(ev.attacking_side) == own, mid


@requires_data
def test_option_values_are_filled_in_every_match():
    for mid in sc.match_ids():
        options = [r for r in _events(mid) if r["event_type"] == "passing_option"]
        for c in OPTION_VALUES:
            filled = sum(r[c] != "" for r in options) / len(options)
            assert filled >= 0.998, f"{mid}: {c} only {filled:.2%} filled"


@requires_data
def test_every_match_fills_the_columns_the_provider_s_layers_read():
    """LAYER_READS, match by match: a column a layer reads that the provider drops, renames or
    stops filling fails here, with the layer that reads it."""
    for mid in sc.match_ids():
        for layer, (kind, least) in LAYER_READS.items():
            rows = (_phases(mid) if kind == "phases"
                    else [r for r in _events(mid) if r["event_type"] == kind])
            for column, share in least.items():
                filled = sum(r.get(column, "") != "" for r in rows) / len(rows)
                assert filled >= share, (f"{mid}, {layer}: {column} filled on {filled:.2%} of "
                                         f"the {kind} rows")


@requires_data
def test_offside_is_labelled_only_as_a_pass_outcome_and_is_rare():
    n = sum(r["event_type"] == "player_possession" and r["pass_outcome"] == "offside"
            for mid in sc.match_ids() for r in _events(mid))
    assert 0 < n < 100
