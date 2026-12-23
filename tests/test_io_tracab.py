"""io/tracab.py against files written here in the TF15 skeleton schema: the parts placed by id,
the people by (team, jersey), the window, the dropped targets and the units guard."""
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
