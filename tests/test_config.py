"""config.py: the data root comes from the argument, then TRACKVIZ_DATA, then the nearest `data`
upwards and the one beside the source, or fails naming where it looked."""
import re

import pytest

from trackviz import config


def test_an_explicit_path_wins_over_the_environment(tmp_path, monkeypatch):
    (tmp_path / "matches").mkdir()
    monkeypatch.setenv(config.ENV_VAR, "/nowhere")
    assert config.data_dir(tmp_path) == tmp_path
    assert config.cache_dir(tmp_path) == tmp_path / "derived"


def test_the_environment_variable_is_read(tmp_path, monkeypatch):
    (tmp_path / "matches").mkdir()
    monkeypatch.setenv(config.ENV_VAR, str(tmp_path))
    assert config.data_dir() == tmp_path


def test_a_root_without_matches_names_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path.resolve()))):
        config.data_dir(tmp_path)


def test_from_a_subfolder_the_nearest_data_upwards_is_found(tmp_path, monkeypatch):
    """A script run from a subfolder finds the nearest `data` above it."""
    (tmp_path / "data" / "matches").mkdir(parents=True)
    deep = tmp_path / "docs" / "prototypes"
    deep.mkdir(parents=True)
    monkeypatch.delenv(config.ENV_VAR, raising=False)
    monkeypatch.chdir(deep)
    assert config.data_dir() == tmp_path / "data"


def test_without_any_data_it_names_both_places_it_searched(tmp_path, monkeypatch):
    monkeypatch.delenv(config.ENV_VAR, raising=False)
    monkeypatch.setattr(config, "_BESIDE_SOURCE", tmp_path / "nowhere")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="upwards or at"):
        config.data_dir()
