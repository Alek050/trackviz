"""pose.py: the provider's manifest, the streamed joints and the angle table built from them."""
import json
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from trackviz import cache, pose


@requires_data
def test_the_pose_matches_come_from_the_provider_manifest():
    assert pose.matches() == [1925299, 1996435]


def test_a_pose_archive_dropped_in_raw_is_picked_up_without_a_manifest_entry(tmp_path):
    (tmp_path / "matches").mkdir()
    (tmp_path / "bodypose" / "raw").mkdir(parents=True)
    (tmp_path / "bodypose" / "MANIFEST.json").write_text(json.dumps({"matches": ["11"]}),
                                                          encoding="utf-8")
    (tmp_path / "bodypose" / "raw" / "22.jsonl.zip").touch()
    assert pose.matches(tmp_path) == [11, 22]


def test_the_manifest_is_read_as_utf8_whatever_the_locale(tmp_path):
    """A read in the locale's encoding warns under -X warn_default_encoding; it raises here."""
    (tmp_path / "matches").mkdir()
    (tmp_path / "bodypose").mkdir()
    (tmp_path / "bodypose" / "MANIFEST.json").write_text(json.dumps({"matches": ["11"]}),
                                                          encoding="utf-8")
    code = ("import warnings; from trackviz import pose; "
            "warnings.simplefilter('error', EncodingWarning); "
            f"assert pose.matches({str(tmp_path)!r}) == [11]")
    done = subprocess.run([sys.executable, "-X", "warn_default_encoding", "-c", code],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]


@requires_data
def test_a_streamed_joint_is_either_whole_or_entirely_missing():
    batch = next(pose.stream_joints(1996435))
    cols = [f"nose_{a}" for a in ("x", "y", "z", "err")]
    assert {"pose_frame_id", "period", "player_id", *cols} <= set(batch.columns)
    assert batch[cols].notna().all(axis=1).sum() > 0
    assert (batch[cols].notna().all(axis=1) == batch[cols].notna().any(axis=1)).all()
    assert (batch.nose_err.dropna() > 0).all()


@requires_data
def test_no_streamed_row_is_left_without_a_single_joint():
    """The file also lists players who are off the pitch, frozen and never resolved."""
    batch = next(pose.stream_joints(1996435, pose.JOINTS))
    xs = batch[[f"{j}_x" for j in pose.JOINTS]]
    assert len(batch) > 0 and xs.notna().any(axis=1).all()


def _archive(root, frame):
    """Match 11's pose archive, written here: one player on one pose frame, every joint resolved.
    Rewritten with a frame number of another length, the archive changes size."""
    (root / "matches").mkdir(exist_ok=True)
    raw = root / "bodypose" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    joints = {j: {"xyz": [1.0 + i / 7, 2.0, 0.5], "p90_mae_cm": 8.5}
              for i, j in enumerate(pose.JOINTS)}
    line = {"frame": frame, "period": 1, "player_data": [{"player_id": 7, "joints": joints}]}
    with zipfile.ZipFile(raw / "11.jsonl.zip", "w") as zf:
        zf.writestr("11.jsonl", json.dumps(line) + "\n")
    return raw


@pytest.mark.parametrize("load", [pose.load_joints, pose.load_angles])
def test_a_table_whose_archive_changed_is_extracted_again(tmp_path, load):
    """The manifest points at the Hub's main revision, so a table read from an older download of
    the archive is not served."""
    _archive(tmp_path, 250)
    assert load(11, tmp_path).pose_frame_id.tolist() == [250]
    _archive(tmp_path, 2500)
    assert load(11, tmp_path).pose_frame_id.tolist() == [2500]


def test_the_joints_are_cached_once_in_float32_as_streamed(tmp_path):
    raw = _archive(tmp_path, 250)
    streamed = next(pose.stream_joints(11, pose.JOINTS, tmp_path))
    first = pose.load_joints(11, tmp_path)
    assert cache.path("pose_joints", 11, tmp_path).exists()
    assert first.lWrist_x.dtype == np.float32 and first.lWrist_err.dtype == np.float32
    assert np.allclose(first[streamed.columns].to_numpy(float), streamed.to_numpy(float))
    (raw / "11.jsonl.zip").unlink()                 # a second read needs only the cache
    assert pose.load_joints(11, tmp_path).equals(first)


def test_the_two_clocks_meet_on_even_tracking_frames():
    assert pose.pose_frame(28130) == 70325.0
    assert np.allclose(pose.tracking_frame([70325, 70326, 70330]), [28130.0, 28130.4, 28132.0])


def _player_facing_plus_x(frames, missing_nose_at=()):
    """A synthetic player at the origin looking along +x, one row per pose frame."""
    pos = {"nose": (0.15, 0.0), "lEar": (0.0, 0.08), "rEar": (0.0, -0.08), "lShoulder": (0.0, 0.2),
           "rShoulder": (0.0, -0.2), "lHip": (0.0, 0.15), "rHip": (0.0, -0.15)}
    rows = []
    for f in frames:
        row = {"pose_frame_id": f, "period": 1, "player_id": 7}
        for joint, (x, y) in pos.items():
            gone = joint == "nose" and f in missing_nose_at
            row |= {f"{joint}_x": np.nan if gone else x, f"{joint}_y": np.nan if gone else y,
                    f"{joint}_z": 1.0, f"{joint}_err": 6.0}
        rows.append(row)
    return pd.DataFrame(rows)


def test_angle_rows_drop_unresolved_players_and_put_every_fifth_frame_on_the_tracking_grid():
    out = pose.angle_rows(_player_facing_plus_x([25, 26, 27], missing_nose_at=(27,)))
    assert out.pose_frame_id.tolist() == [25, 26]
    assert out.frame_id.iloc[0] == 10 and pd.isna(out.frame_id.iloc[1])
    assert np.allclose(out[["head_angle", "shoulder_angle", "hip_angle"]], 0.0)
    assert np.allclose(out.shoulder_width, 0.4)
