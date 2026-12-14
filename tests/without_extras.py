"""A pytest plugin that makes every optional extra unimportable, `models` (databallpy,
accessible-space, unravelsports), `kloppy` and `avatars` (mhr, pymomentum, roma, and torch with
them), so the suite runs with the data and none of them: a test that needs one skips
(`pytest.importorskip`) and none fails for its absence.

    PYTHONPATH=tests python -m pytest -p without_extras tests/ -q -n 6
"""
import importlib.abc
import sys

BLOCKED = ("databallpy", "accessible_space", "unravel", "kloppy", "mhr", "pymomentum", "roma",
           "torch")


class Blocked(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


for loaded in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
    del sys.modules[loaded]
sys.meta_path.insert(0, Blocked())
