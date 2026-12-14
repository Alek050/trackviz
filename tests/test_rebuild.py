"""rebuild.py, the one command from the data to everything derived: every stage runs a script or a
module that exists; a stage that fails is counted, the stages after it still run, and the command
exits 1 naming it; and a stage takes as many workers as its peak per worker fits under the cap, at
most one a unit of work and one a core, one where it runs as a single process."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rebuild", ROOT / "rebuild.py")
rebuild = importlib.util.module_from_spec(spec)
# a dataclass reads its module from sys.modules while it is built
sys.modules["rebuild"] = rebuild
spec.loader.exec_module(rebuild)


def test_every_stage_runs_a_script_or_a_module_that_exists():
    """And its arguments take the command's fill, with no other brace in them."""
    fill = {"jobs": 1, "derived": "d", "specs": "s", "figures": "f"}
    for stage in rebuild.STAGES:
        [a.format(**fill) for a in stage.args]
        first = stage.args[0]
        if first == "-m":
            assert importlib.util.find_spec(stage.args[1]) is not None, stage.name
        elif first != "-c":
            assert Path(first).is_file(), stage.name
        for arg in stage.args:
            if arg.endswith(".py"):
                assert Path(arg).is_file(), (stage.name, arg)


def test_a_failed_stage_is_counted_and_the_rest_still_run(tmp_path, monkeypatch, capsys):
    (tmp_path / "data" / "matches").mkdir(parents=True)
    after = tmp_path / "after"
    monkeypatch.setattr(rebuild, "STAGES", (
        rebuild.Stage("first", ("-c", "pass")),
        rebuild.Stage("broken", ("-c", "raise SystemExit(3)")),
        rebuild.Stage("last", ("-c", f"open({str(after)!r}, 'w').close()"))))
    monkeypatch.setattr(rebuild, "capper", lambda: None)
    code = rebuild.main(["--root", str(tmp_path / "data"), "--out", str(tmp_path / "out")])
    lines = capsys.readouterr().out.splitlines()
    assert code == 1 and after.exists()
    assert lines[-1] == "1 of 3 stages failed: broken"
    assert [line.split()[:2] for line in lines[-4:-1]] == [["first", "0"], ["broken", "3"],
                                                           ["last", "0"]]


def test_a_stage_takes_the_workers_its_peak_fits_under_the_cap(monkeypatch):
    monkeypatch.setattr(rebuild.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(rebuild, "units", lambda per, root: {"match": 20, "pose": 2}[per])
    stage = rebuild.Stage("s", ("-c", "pass"), 3.1)
    assert rebuild.workers(stage, 16.0, Path(".")) == 5
    assert rebuild.workers(stage, 2.0, Path(".")) == 1
    assert rebuild.workers(rebuild.Stage("s", ("-c", "pass"), 0.1), 16.0, Path(".")) == 20
    assert rebuild.workers(rebuild.Stage("s", ("-c", "pass"), 0.1, "pose"), 16.0, Path(".")) == 2
    assert rebuild.workers(rebuild.Stage("s", ("-c", "pass")), 16.0, Path(".")) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="systemd's scopes are Linux's")
def test_a_capped_stage_runs_under_its_cap():
    """Where systemd starts a scope, a stage that asks for more than the cap is killed."""
    prefix = rebuild.capper()
    if prefix is None:
        pytest.skip("systemd cannot start a scope here")
    code, _ = rebuild.run(rebuild.Stage("big", ("-c", "x = bytearray(600 * 2 ** 20)")), {}, prefix,
                          0.25, dict(rebuild.os.environ))
    assert code != 0
    code, _ = rebuild.run(rebuild.Stage("small", ("-c", "x = bytearray(50 * 2 ** 20)")), {}, prefix,
                          0.25, dict(rebuild.os.environ))
    assert code == 0
