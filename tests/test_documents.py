"""The pages a reader meets first: the README inside the Cup's limits, and the code the README and
the guide print, which parses as printed and, the guide's, draws its model through its entry point.
The whole of each is run by docs/research/checks/printed_code.py."""
import ast
import importlib.util
import re
import tomllib
from pathlib import Path

import pytest

from conftest import requires_data

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/your_model.md"
spec = importlib.util.spec_from_file_location("printed_code",
                                              ROOT / "docs/research/checks/printed_code.py")
printed_code = importlib.util.module_from_spec(spec)
spec.loader.exec_module(printed_code)


def printed(path: Path) -> list:
    return printed_code.blocks(path.read_text(encoding="utf-8"))


def test_the_readme_keeps_to_the_cup_s_limits():
    """1,000 words at most, counted as `wc -w` does, and two figures or tables in total, the logo
    and the badges aside, which are set in HTML."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    tables = re.findall(r"^\|[-:| ]+\|$", text, re.M)
    assert len(text.split()) <= 1000
    assert len(re.findall(r"!\[", text)) + len(tables) == 2


@pytest.mark.parametrize("page", [ROOT / "README.md", GUIDE], ids=lambda p: p.name)
def test_the_code_a_page_prints_parses(page):
    """Every Python block and every TOML one, and each names the file it goes in where the page
    runs it by name."""
    found = printed(page)
    assert found
    for b in found:
        if b.language == "python":
            ast.parse(b.text)
        if b.language == "toml":
            tomllib.loads(b.text)
    named = {b.title for b in found if b.title}
    for b in found:
        if b.language == "bash":
            ran = {f for f in re.findall(r"python (?:-m pytest )?([\w/.]+\.py)", b.text)}
            assert all(f in named or (ROOT / f).is_file() for f in ran), b.text


@requires_data
def test_the_guide_s_model_draws_and_agrees_with_the_provider(tmp_path, monkeypatch):
    """The guide's package, written from its own blocks and declared as its pyproject.toml says,
    is found by its entry point, gives the two distances the guide opens on and one for each
    outfield player of the team on the ball, draws its figure and passes the test the guide
    prints."""
    import matplotlib.pyplot as plt

    from trackviz import layers
    from trackviz.scene import Scene
    from trackviz.viz import canvas
    files = {b.title: b.text for b in printed(GUIDE) if b.title}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    project = tomllib.loads(files["pyproject.toml"])["project"]
    dist = tmp_path / f"who_is_free-{project['version']}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {project['name']}\n"
                                   f"Version: {project['version']}\n")
    (points,) = project["entry-points"].items()
    (dist / "entry_points.txt").write_text(
        f"[{points[0]}]\n" + "".join(f"{k} = {v}\n" for k, v in points[1].items()))
    monkeypatch.syspath_prepend(str(tmp_path))
    scene = Scene.load(1996435)
    layer = layers.get("who_is_free")
    (out,) = layers.run(layer, scene.at(21272))
    assert len(out.values) == 10 and out.provenance == "derived"
    ids = scene.match.roster.set_index("short_name")["player_id"]
    said = [f"{out.values[ids[name]]:.1f} m" for name in ("P. Klimala", "J. Lolley")]
    assert said == ["1.9 m", "7.1 m"] and all(s in GUIDE.read_text() for s in said)
    c = canvas.figure(scene, 21272, [layer])
    try:
        words = {x.get_text() for x in c.legend.ax.texts}
        assert {"Nearest opponent", "Metres", "3 m", "6 m", "10 m or more"} <= words
    finally:
        plt.close(c.fig)
    namespace: dict = {}
    exec(compile(files["test_who_is_free.py"], "test_who_is_free.py", "exec"), namespace)
    namespace["test_it_agrees_with_the_provider"]()
