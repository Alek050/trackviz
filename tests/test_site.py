"""The documentation site: its reference covers the package, its gallery prints the code of every
picture it shows, and the docstrings reach it as lists and links. `docs/site/build.py` builds it
whole, in strict mode, where the data and the `docs` extra are."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs/site"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"site_{name}", SITE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build = load("build")


def test_the_reference_has_a_page_for_every_module():
    """A module added to the package is added to the site's navigation, once. A port's module,
    the numbers one JavaScript port reads, is the ports' package's page's, which says what each
    holds (`trackviz.viewer.ports`)."""
    paths = (p.relative_to(ROOT / "src").with_suffix("") for p in (ROOT / "src").rglob("*.py"))
    modules = {".".join(p.parts).removesuffix(".__init__") for p in paths if p.name != "__main__"}
    modules = {m for m in modules if not m.startswith("trackviz.viewer.ports.")}
    listed = build.modules(build.CONFIG["nav"])
    assert len(listed) == len(set(listed)) and set(listed) == modules


def test_every_picture_of_the_gallery_is_saved_by_the_code_above_it():
    text = (SITE / "pages/gallery.md").read_text(encoding="utf-8")
    saved = []
    for b in build.blocks(text):
        saved += re.findall(r'\.save\("([\w-]+\.png)"\)', b.text)
    assert len(saved) > 25
    assert [Path(p).name for p in build.PICTURE.findall(text)] == saved


def test_what_a_page_takes_from_the_readme_is_there():
    """Each section a page asks for by name, its blocks of code alone where it asks for those."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    asked = [m for p in (SITE / "pages").glob("*.md")
             for m in build.ASKED.findall(p.read_text(encoding="utf-8"))]
    assert len(asked) == 3
    for title, code in asked:
        text = build.section(readme, title, bool(code))
        assert "```" in text and "## " not in text
    with pytest.raises(SystemExit, match="no section"):
        build.section(readme, "Nothing by this name")


def test_a_docstring_s_aligned_rows_become_a_list_and_its_names_links():
    griffe = pytest.importorskip("griffe")
    docstrings = load("docstrings")
    rows = "What it takes.\n\nkeeper   the goalkeeper\n         included\nteam     the team drawn"
    assert docstrings.listed(rows) == ("What it takes.\n\n- `keeper` the goalkeeper included\n"
                                       "- `team` the team drawn")
    code = "Run it:\n\n    python -m a      every layer\n    python -m b      one layer"
    assert docstrings.listed(code) == code
    prose = "One sentence.  Two spaces in it,\nand a second line."
    assert docstrings.listed(prose) == prose
    module = griffe.visit("trackviz", Path("trackviz.py"), 'def run():\n    """Runs."""\n')
    known = {"trackviz", "trackviz.run"}
    assert docstrings.linked("See `run` and `walk`.", module, known) == (
        "See [`run`][trackviz.run] and `walk`.")
    assert docstrings.linked("as [byte][value], `a[0][1]`", module, known) == (
        r"as [byte]\[value], `a[0][1]`")
