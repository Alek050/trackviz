"""cache.py: built on first load and rebuilt when its files change, exact in float32, safe when
builds of one match run at once, and the same bytes in parallel as in serial."""
import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import pytest
from conftest import DATA_DIR, requires_data
from joblib import Parallel, delayed

from trackviz import cache, kinematics, offside, orientation, pose
from trackviz.io import skillcorner as sc

MID = 1996435


def _root(path):
    """A data root that sees the real matches and starts with an empty cache."""
    path.mkdir(exist_ok=True)
    (path / "matches").symlink_to(DATA_DIR / "matches")
    return path


def _match(root, x0):
    """A one-match data root written here: a home and an away player over three frames, the home
    one from x0. Rewritten with an x0 of another length, the tracking file changes size."""
    folder = root / "matches" / "1"
    folder.mkdir(parents=True, exist_ok=True)
    role = {"acronym": "CF", "position_group": "Center Forward"}
    players = [{"id": n, "team_id": t, "number": n, "short_name": f"P{n}", "player_role": role,
                "playing_time": {"total": None}} for n, t in ((1, 10), (2, 20))]
    (folder / "1_match.json").write_text(json.dumps({
        "id": 1, "pitch_length": 105, "pitch_width": 68, "home_team": {"id": 10},
        "away_team": {"id": 20}, "home_team_side": ["left_to_right", "right_to_left"],
        "players": players}), encoding="utf-8")
    frames = [{"frame": f, "period": 1, "timestamp": f"00:00:0{f}.00",
               "ball_data": {"x": 0.0, "y": 0.0, "z": 0.0},
               "possession": {"player_id": None, "group": None},
               "player_data": [{"player_id": 1, "x": x0 + f, "y": 0.0},
                               {"player_id": 2, "x": -x0, "y": 0.0}]} for f in range(3)]
    (folder / "1_tracking_extrapolated.jsonl").write_text(
        "".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")
    return root


@requires_data
def test_loading_builds_on_first_use_and_keeps_the_files_centimetres(tmp_path):
    root = _root(tmp_path / "data")
    players = cache.load(MID, root=root)
    assert cache.path("frames", MID, root).exists()
    assert players.x.dtype == np.float32
    assert {"vx", "vy", "vel", "vx_causal", "vy_causal", "vel_causal"} <= set(players.columns)
    _, raw = sc.read_tracking(MID, root)
    for c in ("x", "y"):
        assert (np.round(players[c].to_numpy(float), 2) == np.round(raw[c].to_numpy(), 2)).all()


@requires_data
def test_the_parallel_build_writes_the_same_bytes_as_the_serial_one(tmp_path):
    serial, parallel = _root(tmp_path / "serial"), _root(tmp_path / "parallel")
    cache.build(MID, root=serial)
    cache.build_all([MID], jobs=2, root=parallel)
    for table in ("frames", "players"):
        assert (cache.path(table, MID, serial).read_bytes()
                == cache.path(table, MID, parallel).read_bytes())


@requires_data
def test_first_loads_of_one_match_at_once_all_succeed_and_leave_no_temporary_file(tmp_path):
    """Four workers that find no cache build it at the same time, each through its own file."""
    root = _root(tmp_path / "data")
    loads = Parallel(n_jobs=4)(delayed(cache.load)(MID, root=root, columns=["x"]) for _ in range(4))
    assert all(df.equals(loads[0]) for df in loads) and len(loads[0]) > 0
    assert sorted(p.suffix for p in cache.cache_dir(root).iterdir()) == [".parquet", ".parquet"]


def test_a_table_whose_files_changed_is_rebuilt(tmp_path):
    """The data is re-published in place, so a table built from older files is not served."""
    root = _match(tmp_path, 1.0)
    assert cache.load(1, root=root).x.iloc[0] == 1.0
    _match(tmp_path, 12.5)
    assert cache.load(1, root=root).x.iloc[0] == 12.5


def test_a_table_whose_files_are_gone_is_still_served(tmp_path):
    """With nothing left to rebuild from, the cache is all there is."""
    root = _match(tmp_path, 1.0)
    built = cache.load(1, root=root)
    (root / "matches" / "1" / "1_tracking_extrapolated.jsonl").unlink()
    assert cache.load(1, root=root).equals(built)


def test_the_code_behind_each_cached_table_is_pinned_to_its_version():
    """The cache cannot see a change of logic. When this fails, the code that derives a table has
    changed: rebuild the cache beside the old one, bump the number in cache.VERSIONS of every table
    whose bytes moved, and pin the new hash here."""
    sources = {
        "frames": [sc.read_tracking],
        "players": [sc.read_tracking, kinematics.run_starts, kinematics.velocities,
                    kinematics.with_velocities],
        "pose_angles": [pose.stream_joints, pose.angle_rows, pose.tracking_frame,
                        orientation.from_pose, orientation.facing_from_axis, orientation.head_yaw],
        "pose_joints": [pose.stream_joints, pose.load_joints],
        # the bodies are fitted by the 3D viewer's build of a whole match, which the cache cannot
        # rerun: pinned here is what puts their extents on the tracking
        "bodies": [offside.extents, pose.pose_frame],
    }
    pinned = {"frames": (3, "351204253dc6"), "players": (4, "0adecdd3afee"),
              "pose_angles": (4, "39b6c100c0e6"), "pose_joints": (2, "cd1b9749132f"),
              "bodies": (1, "09678680cc8c")}
    got = {t: (cache.VERSIONS[t], hashlib.sha256(
        "".join(inspect.getsource(f) for f in fs).encode()).hexdigest()[:12])
        for t, fs in sources.items()}
    assert got == pinned


def test_a_write_that_dies_halfway_leaves_nothing_behind(tmp_path, monkeypatch):
    """A writer that fails after its first bytes leaves neither the table nor a temporary file."""
    def dies(table, where, **kwargs):
        with open(where, "wb") as fh:
            fh.write(b"PAR1 half a file")
        raise OSError("the disk went away")
    monkeypatch.setattr(cache.pq, "write_table", dies)
    with pytest.raises(OSError):
        cache.write(pd.DataFrame({"x": [1.0]}), tmp_path / "t.parquet")
    assert list(tmp_path.iterdir()) == []
