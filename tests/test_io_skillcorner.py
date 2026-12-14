"""io/skillcorner.py against a real match and against a sheet written here: the canonical tables and
the traps the reader guards. What the data holds in every match is test_data_contract.py's."""
import json
import subprocess
import sys

import pytest
from conftest import requires_data

from trackviz.io import FRAME_COLUMNS, PLAYER_COLUMNS
from trackviz.io import skillcorner as sc

MID = 1996435


@pytest.fixture(scope="module")
def tracking():
    match = sc.read_match(MID)
    return (match, *sc.read_tracking(MID, match=match))


def _sheet(root, team_ids):
    """A sheet holding only what read_match reads, one player per team id given, none ever on."""
    folder = root / "matches" / "1"
    folder.mkdir(parents=True)
    players = [{"id": n, "team_id": t, "number": n, "short_name": f"P{n}",
                "player_role": {"acronym": "CF", "position_group": "Center Forward"},
                "playing_time": {"total": None}} for n, t in enumerate(team_ids)]
    (folder / "1_match.json").write_text(json.dumps({
        "id": 1, "pitch_length": 105, "pitch_width": 68, "home_team": {"id": 10},
        "away_team": {"id": 20}, "home_team_side": ["left_to_right", "right_to_left"],
        "players": players}), encoding="utf-8")
    return root


def test_the_sheet_sides_each_player_by_team_id_and_raises_on_a_third_team(tmp_path):
    roster = sc.read_match(1, _sheet(tmp_path / "two", [10, 20, 20])).roster
    assert list(roster.team) == ["home", "away", "away"]
    assert str(roster.start_frame.dtype) == "Int64" and roster.start_frame.isna().all()
    with pytest.raises(KeyError):
        sc.read_match(1, _sheet(tmp_path / "three", [10, 20, 30]))


def test_match_ids_skip_folders_that_are_not_a_match(tmp_path):
    for name in ("10", "2", ".ipynb_checkpoints", "__MACOSX"):
        (tmp_path / "matches" / name).mkdir(parents=True)
    assert sc.match_ids(tmp_path) == [2, 10]


@requires_data
def test_match_ids_are_sorted_unique_and_each_has_a_sheet():
    """How many there are is test_data_contract.py's to pin; the reader takes whatever is on
    disk."""
    ids = sc.match_ids()
    assert ids == sorted(set(ids)) and MID in ids
    assert all(sc.match_file(m, "match.json").exists() for m in ids)


@requires_data
def test_the_match_sheet_surfaces_pitch_sides_team_ids_and_roster(tracking):
    match, _, _ = tracking
    assert (match.pitch_length, match.pitch_width) == (105.0, 68.0)
    assert len(match.play_direction) == 2
    assert match.roster.player_id.is_unique
    assert set(match.roster.team) == {"home", "away"}
    by_side = match.roster.drop_duplicates("team").set_index("team").team_id.to_dict()
    assert by_side == match.team_ids


@requires_data
def test_tables_carry_the_canonical_columns_and_no_periodless_frame(tracking):
    _, frames, players = tracking
    assert tuple(frames.columns) == FRAME_COLUMNS
    assert tuple(players.columns) == PLAYER_COLUMNS
    assert frames.period.notna().all()


@requires_data
def test_the_player_in_possession_belongs_to_the_team_in_possession(tracking):
    """The provider's possession group maps onto the sheet's team ids, and none is lost."""
    match, frames, _ = tracking
    assert set(frames.ball_poss_team_id.dropna()) == set(match.team_ids.values())
    with_player = frames.dropna(subset=["ball_poss_player_id"])
    team_of = match.roster.set_index("player_id").team_id
    assert len(with_player) > 0
    assert (with_player.ball_poss_team_id.to_numpy()
            == team_of.loc[with_player.ball_poss_player_id].to_numpy()).all()


@requires_data
def test_tracking_ids_are_the_sheet_id_never_the_trackable_object(tracking):
    match, _, players = tracking
    ids = set(players.player_id)
    assert ids <= set(match.roster.player_id)
    assert not ids & {p["trackable_object"] for p in match.sheet["players"]}


@requires_data
def test_event_columns_are_selected_at_read_time_and_a_missing_one_raises():
    events = sc.read_events(MID, columns=["event_id", "event_type"])
    assert list(events.columns) == ["event_id", "event_type"] and len(events) > 0
    with pytest.raises(ValueError):
        sc.read_events(MID, columns=["no_such_column"])
    assert len(sc.read_phases(MID)) > 0


def test_the_aggregates_of_a_kind_are_every_file_of_that_kind_whatever_it_names(tmp_path):
    """Two files of physical aggregates made up here, under two names, read as one table, or
    only the columns asked for; a file of another kind is left out, and a kind with no file
    raises."""
    folder = tmp_path / "aggregates"
    folder.mkdir()
    (tmp_path / "matches").mkdir()
    (folder / "aus1league_physicalaggregates_20242025.csv").write_text(
        "player_id,psv99\n1,28.0\n1,29.5\n", encoding="utf-8")
    (folder / "madeup_physicalaggregates_20252026.csv").write_text(
        "player_id,psv99\n2,31.0\n", encoding="utf-8")
    (folder / "aus1league_passingaggregates_20242025.csv").write_text(
        "player_id,count_pass\n9,40\n", encoding="utf-8")
    got = sc.read_aggregates("physical", root=tmp_path)
    assert got.to_dict("list") == {"player_id": [1, 1, 2], "psv99": [28.0, 29.5, 31.0]}
    assert list(sc.read_aggregates("physical", ["psv99"], tmp_path).columns) == ["psv99"]
    with pytest.raises(FileNotFoundError, match="no obr aggregates"):
        sc.read_aggregates("obr", root=tmp_path)


@requires_data
def test_the_season_s_aggregates_read_and_a_player_holds_several_physical_rows():
    """Every kind has rows; the physical ones carry a `psv99` on each and more than one row for
    some players, one per team and position group, so they are collapsed before a join."""
    rows = sc.read_aggregates("physical", ["player_id", "psv99"])
    assert rows["psv99"].notna().all() and rows["player_id"].duplicated().any()
    assert all(len(sc.read_aggregates(kind)) for kind in ("obr", "passing"))


@requires_data
def test_csv_booleans_arrive_as_nullable_booleans_blanks_or_not():
    """pandas alone hands a column of True and False over as object when it has blanks
    (lead_to_different_phase) and as bool when it has none (lead_to_goal, and every one of the
    phases'): both readers give each such column the one type, blanks kept."""
    events, phases = sc.read_events(MID), sc.read_phases(MID)
    flag = events["lead_to_different_phase"]
    assert str(flag.dtype) == "boolean" and flag.isna().any() and flag.fillna(False).any()
    assert {str(events["lead_to_goal"].dtype),
            str(phases["team_possession_lead_to_goal"].dtype)} == {"boolean"}
    for df in (events, phases):
        kinds = df.dtypes.astype(str)
        loose = [c for c in kinds.index[kinds == "object"]
                 if df[c].notna().any() and df[c].dropna().map(type).isin([bool]).all()]
        assert loose == [] and not (kinds == "bool").any()


@requires_data
def test_a_match_hashes_and_compares_by_identity(tracking):
    """A field-wise hash or == would trip on the roster DataFrame and the sheet dict."""
    match, _, _ = tracking
    assert hash(match) == hash(match) and match == match and match != sc.read_match(MID)


@requires_data
def test_no_reader_falls_back_to_the_locale_encoding():
    """Python before 3.15 reads text in the locale's encoding unless told, cp1252 on a Western
    Windows, where the sheets' names come out garbled or fail to decode; -X
    warn_default_encoding turns every such read into a warning, raised here."""
    code = ("import warnings; from trackviz.io import skillcorner as sc; "
            "warnings.simplefilter('error', EncodingWarning); "
            f"sc.read_match({MID}); sc.read_events({MID}, columns=['event_id']); "
            f"sc.read_phases({MID})")
    done = subprocess.run([sys.executable, "-X", "warn_default_encoding", "-c", code],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]
