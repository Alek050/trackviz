"""The package imports, and every module documents itself. The modules are found on disk, so a new
one is checked the day it lands. The `avatars` extra's skip without it, the viewer's modules that
fit the bodies with them, and so does the annealing, which extends databallpy's classes, without
the `models` one; the avatars' xdist group does not hold them on one worker under pytest 9.2 and
pytest-xdist 3.8."""
import importlib
import pathlib
import pkgutil

import pytest

import trackviz

MODULES = ["trackviz"] + sorted(
    m.name for m in pkgutil.walk_packages(trackviz.__path__, "trackviz."))
AVATARS = ("trackviz.avatar", "trackviz.kit")
VIEWER = ("trackviz.viewer.data", "trackviz.viewer.page", "trackviz.viewer.__main__")
# a module that needs an extra's libraries to import, with the libraries it skips without
EXTRAS = dict.fromkeys(AVATARS + VIEWER, ("torch", "mhr")) | {"trackviz.annealing": ("databallpy",)}
NAMES = [pytest.param(name, marks=pytest.mark.xdist_group("mhr")) if name in AVATARS else name
         for name in MODULES]


def load(name):
    for library in EXTRAS.get(name, ()):
        pytest.importorskip(library)
    return importlib.import_module(name)


def test_every_module_on_disk_is_listed():
    """pkgutil's list against a second reading: every .py under the package's folder."""
    src = pathlib.Path(trackviz.__file__).parent
    on_disk = {".".join(("trackviz",) + p.relative_to(src).with_suffix("").parts)
               .removesuffix(".__init__") for p in src.rglob("*.py")}
    assert on_disk == set(MODULES) and set(EXTRAS) <= on_disk


@pytest.mark.parametrize("name", NAMES)
def test_module_imports(name):
    load(name)


@pytest.mark.parametrize("name", NAMES)
def test_module_documents_itself(name):
    """The module docstring is where the why lives; a module without one explains nothing."""
    doc = load(name).__doc__
    assert doc and len(doc.strip()) > 80, f"{name} needs a real module docstring"
