"""io/tracab.py against files written here in the TF15 skeleton schema: the parts placed by id,
the people by (team, jersey), the window, the dropped targets and the units guard."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trackviz.io import tracab


def _target(team, jersey, base, shuffle=False, extra_part=False, scale=1.0):
    """One skeleton: part id k at base + (0, 0, k/10) metres, the nose at 1.65 m."""
    ids = list(tracab.PARTS)
    if shuffle:
        ids = ids[::-1]
    parts = [{"name": k, "position_x": base[0] * scale, "position_y": base[1] * scale,
              "position_z": (1.65 if k == 2 else k / 10) * scale} for k in ids]
    if extra_part:
        parts.append({"name": 99, "position_x": 0.0, "position_y": 0.0, "position_z": 0.0})
    return {"jersey_number": jersey, "parts": parts, "parts_count": len(parts), "team": team}


def _write(path, frames, meta=None, scale=1.0):
    """A file of `frames`: (frame_number, [(team, jersey, (x, y)), ...], ball or None)."""
    rows = []
    for number, people, ball in frames:
        targets = [_target(t, j, xy, shuffle=(j % 2 == 1), extra_part=(j == 7), scale=scale)
                   for t, j, xy in people]
        rows.append({"ball": None if ball is None else
                     {"position_x": ball[0], "position_y": ball[1], "position_z": ball[2],
                      "velocity_x": 0.0, "velocity_y": 0.0, "velocity_z": 0.0},
                     "ball_exists": ball is not None, "frame_number": number,
                     "skeleton_count": len(targets), "skeletons": targets, "type": 1,
                     "version": 1})
    table = pa.Table.from_pylist(rows, schema=tracab.schema())
    if meta:
        table = table.replace_schema_metadata({k: str(v) for k, v in meta.items()})
    pq.write_table(table, path, row_group_size=2)
    return path


@pytest.fixture
def match_file(tmp_path):
    people = [(1, 4, (1.0, 2.0)), (0, 7, (-3.0, 5.0)), (3, 0, (0.0, 0.0)), (-1, -1, (9.0, 9.0)),
              (5, 12, (8.0, 8.0))]
    frames = [(100 + i, people if i != 2 else people[1:], (float(i), 0.0, 0.11) if i != 3 else
               None) for i in range(6)]
    # frames arrive out of order: the reader sorts them
    frames = frames[3:] + frames[:3]
    return _write(tmp_path / "m.parquet", frames, meta={"framerate": 25, "phase_1_start": 100,
                                                        "home_team_id": 11})


def test_metadata_is_read_without_rows(match_file):
    meta = tracab.metadata(match_file)
    assert meta["framerate"] == 25 and meta["phase_1_start"] == 100 and meta["home_team_id"] == 11


def test_people_are_home_away_officials_and_parts_go_by_id(match_file):
    s = tracab.read_skeletons(match_file)
    assert list(s.frame) == [100, 101, 102, 103, 104, 105]
    assert list(s.team) == [1, 0, 3] and list(s.jersey) == [4, 7, 0]
    assert s.points.shape == (6, 3, 21, 3) and s.points.dtype == np.float32
    # away #7 lists its parts reversed, with an unassigned id 99: each lands on its own slot
    z = s.points[0, 1, :, 2]
    expected = [1.65 if k == 2 else k / 10 for k in tracab.PARTS]
    np.testing.assert_allclose(z, expected, rtol=1e-6)
    np.testing.assert_allclose(s.points[0, 1, :, :2], np.tile([-3.0, 5.0], (21, 1)))
    assert s.fps == 25


def test_absent_people_and_ball_are_nan(match_file):
    s = tracab.read_skeletons(match_file)
    assert np.isnan(s.points[2, 0]).all() and np.isfinite(s.points[2, 1]).all()
    assert np.isnan(s.ball[3]).all()
    np.testing.assert_allclose(s.ball[4], [4.0, 0.0, 0.11], rtol=1e-6)


def test_a_window_reads_only_its_frames(match_file):
    s = tracab.read_skeletons(match_file, first=101, last=103)
    assert list(s.frame) == [101, 102, 103] and s.points.shape[0] == 3


def test_a_window_past_the_file_is_empty(match_file):
    s = tracab.read_skeletons(match_file, first=10_000, last=10_100)
    assert len(s.frame) == 0 and s.points.shape == (0, 0, 21, 3) and s.ball.shape == (0, 3)


def test_teams_filter_drops_the_officials(match_file):
    s = tracab.read_skeletons(match_file, teams=(1, 0))
    assert list(s.team) == [1, 0]


def test_a_file_in_centimetres_raises(tmp_path):
    path = _write(tmp_path / "cm.parquet", [(1, [(1, 4, (1.0, 2.0))], None)], scale=100.0)
    with pytest.raises(ValueError, match="centimetres"):
        tracab.read_skeletons(path)


def test_a_person_twice_in_one_frame_raises(tmp_path):
    path = _write(tmp_path / "twice.parquet", [(1, [(1, 4, (1.0, 2.0)), (1, 4, (2.0, 2.0))],
                                                None)])
    with pytest.raises(ValueError, match="twice"):
        tracab.read_skeletons(path)


_XML = """\ufeff<?xml version="1.0" encoding="utf-8"?>
<TracabMetaData sVersion="1.0">
  <match iId="1234" dtDate="2026-12-20 14:30:00" iFrameRateFps="25" fPitchXSizeMeters="105.00"
         fPitchYSizeMeters="68.00" fTrackingAreaXSizeMeters="111.00"
         fTrackingAreaYSizeMeters="88.00">
    <period iId="1" iStartFrame="1307444" iEndFrame="1377444"/>
    <period iId="2" iStartFrame="1400000" iEndFrame="1475000"/>
    <period iId="3" iStartFrame="0" iEndFrame="0"/>
  </match>
  <HomeTeam><TeamId>1</TeamId><LongName>Feyenoord</LongName><Players>
    <Player><PlayerId>11</PlayerId><FirstName>Anna</FirstName><LastName>de Vries</LastName>
      <JerseyNo>4</JerseyNo><StartFrameCount>1307444</StartFrameCount>
      <EndFrameCount>1475000</EndFrameCount></Player>
    <Player><PlayerId>12</PlayerId><FirstName></FirstName><LastName>Mono</LastName>
      <JerseyNo>9</JerseyNo><StartFrameCount>0</StartFrameCount>
      <EndFrameCount>0</EndFrameCount></Player>
  </Players></HomeTeam>
  <AwayTeam><TeamId>2</TeamId><LongName>FC Twente</LongName><Players>
    <Player><PlayerId>21</PlayerId><FirstName>Bo</FirstName><LastName>Jansen</LastName>
      <JerseyNo>7</JerseyNo></Player>
  </Players></AwayTeam>
</TracabMetaData>
"""


def test_the_xml_metadata_gives_periods_teams_and_names(tmp_path):
    path = tmp_path / "match_metadata.xml"
    path.write_text(_XML, encoding="utf-8")
    info = tracab.read_match_info(path)
    assert info.game_id == 1234 and info.fps == 25 and info.pitch == (105.0, 68.0)
    assert info.periods == {1: (1307444, 1377444), 2: (1400000, 1475000)}
    assert info.teams == {1: "Feyenoord", 0: "FC Twente"} and info.team_ids == {1: 1, 0: 2}
    assert info.name(1, 4) == "de Vries" and info.name(1, 9) == "Mono"
    assert info.name(0, 7) == "Jansen" and info.name(0, 4) is None


def test_the_json_metadata_reads_the_same(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({
        "GameID": 5, "FrameRate": 25, "PitchLongSide": 10500, "PitchShortSide": 6800,
        "Kickoff": "2026-12-20 14:30:00", "Phase1StartFrame": 100, "Phase1EndFrame": 200,
        "Phase2StartFrame": 0, "Phase2EndFrame": 0,
        "HomeTeam": {"TeamID": 1, "LongName": "Home FC", "Players": [
            {"PlayerID": 3, "FirstName": "A", "LastName": "B", "JerseyNo": 10}]},
        "AwayTeam": {"TeamID": 2, "LongName": "Away FC", "Players": []}}), encoding="utf-8")
    info = tracab.read_match_info(path)
    assert info.fps == 25 and info.periods == {1: (100, 200)} and info.pitch == (105.0, 68.0)
    assert info.teams == {1: "Home FC", 0: "Away FC"} and info.name(1, 10) == "B"


def test_the_metadata_file_is_found_next_to_the_skeletons(tmp_path):
    (tmp_path / "2026-12-20 Feyenoord vs FC Twente skeletal.parquet").write_bytes(b"")
    (tmp_path / "notes.json").write_text('{"x": 1}', encoding="utf-8")
    (tmp_path / "other.xml").write_text("<root/>", encoding="utf-8")
    assert tracab.find_match_info(tmp_path / "2026-12-20 Feyenoord vs FC Twente skeletal"
                                  ".parquet") is None
    (tmp_path / "2026-12-20 Feyenoord vs FC Twente metadata.xml").write_text(_XML,
                                                                            encoding="utf-8")
    (tmp_path / "zzz.xml").write_text(_XML, encoding="utf-8")
    found = tracab.find_match_info(tmp_path / "2026-12-20 Feyenoord vs FC Twente skeletal.parquet")
    assert found.name == "2026-12-20 Feyenoord vs FC Twente metadata.xml"
