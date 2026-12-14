"""layers.py: a layer declares its sources and returns one of six outputs, a layer shipped here
carries its validation card, and a model from another package runs through the registry without a
line of trackviz changed."""
import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers
from trackviz.io import Match

PLUGIN = Path(__file__).parent / "plugins" / "xregain"


def _ctx(moved=frozenset()) -> layers.Context:
    match = Match(match_id=1, pitch_length=105.0, pitch_width=68.0,
                  play_direction=("left_to_right", "right_to_left"),
                  team_ids={"home": 10, "away": 20}, roster=pd.DataFrame(), sheet={})
    frame = pd.Series({"frame_id": 0, "period": 1, "ball_x": 0.0, "ball_y": 0.0, "ball_z": 0.1})
    players = pd.DataFrame({"frame_id": 0, "period": 1, "player_id": [1, 2],
                            "team": ["home", "away"], "x": [3.0, 0.0], "y": [4.0, 5.0]})
    return layers.Context(match=match, frame=frame, players=players, moved=moved)


class BallDistance(layers.Layer):
    name = "ball_distance"
    citation = "a test"
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = ("tests/test_layers.py::"
                 "test_run_fills_in_the_layers_provenance_and_tags_a_moved_frame_as_moved",)

    def compute(self, ctx):
        p = ctx.players.set_index("player_id")
        return layers.PerPlayer(values=np.hypot(p.x - ctx.frame.ball_x, p.y - ctx.frame.ball_y))


class ProviderValue(BallDistance):
    name = "provider_value"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = False


def test_run_fills_in_the_layers_provenance_and_tags_a_moved_frame_as_moved():
    (real,) = layers.run(BallDistance(), _ctx())
    assert real.provenance == "derived" and real.values.to_dict() == {1: 5.0, 2: 5.0}
    (moved,) = layers.run(BallDistance(), _ctx(moved=frozenset({1})))
    assert moved.provenance == "moved"


def test_a_layer_that_does_not_recompute_is_not_offered_on_a_moved_frame():
    assert len(layers.run(ProviderValue(), _ctx())) == 1
    assert layers.run(ProviderValue(), _ctx(moved=frozenset({2}))) == ()


def test_a_layer_that_does_not_declare_its_sources_is_refused(monkeypatch):
    monkeypatch.setattr(layers, "_BUILT_IN", {})

    class NoCitation(BallDistance):
        citation = ""

    class Unknown(BallDistance):
        verdict = "GUESS"

    with pytest.raises(TypeError, match="citation"):
        layers.register(NoCitation)
    with pytest.raises(ValueError, match="verdict"):
        layers.register(Unknown)
    with pytest.raises(TypeError, match="concrete"):
        layers.register(layers.Layer)


def test_a_layer_shipped_without_a_card_is_refused_and_so_is_a_card_that_names_no_test(
        monkeypatch):
    """`register` takes the layers shipped here, each naming the tests that pin it by their
    pytest node ids."""
    monkeypatch.setattr(layers, "_BUILT_IN", {})

    class NoCard(BallDistance):
        pinned_by = ()

    class NotAnId(BallDistance):
        pinned_by = ("its tests",)

    with pytest.raises(TypeError, match="pinned_by"):
        layers.register(NoCard)
    with pytest.raises(TypeError, match="node ids"):
        layers.register(NotAnId)


def test_every_layer_shipped_names_tests_that_are_in_the_file_it_names():
    """Each layer of the package carries its card, and each test it names is a function of that
    name in a file pytest collects, read off the file itself; a layer of the provider's names a
    test of test_data_contract.py among them."""
    root = Path(__file__).parent.parent
    shipped = {n: c for n, c in layers.available().items() if c.__module__.startswith("trackviz.")}
    assert shipped
    for name, cls in shipped.items():
        assert cls.pinned_by, name
        if cls.verdict == "PROVIDER":
            assert any(n.startswith("tests/test_data_contract.py::") for n in cls.pinned_by), name
        for node in cls.pinned_by:
            file, test = node.split("::")
            assert Path(file).name.startswith("test_") and test.startswith("test_"), node
            defined = {f.name for f in ast.parse((root / file).read_text()).body
                       if isinstance(f, ast.FunctionDef)}
            assert test in defined, (name, node)


def test_each_output_refuses_geometry_a_renderer_could_not_draw():
    with pytest.raises(ValueError, match="ny, nx"):
        layers.Surface(x=np.arange(3), y=np.arange(2), values=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="polygon"):
        layers.Mark(kind="polygon", xy=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="to_id"):
        layers.PerPair(pairs=pd.DataFrame({"from_id": [1], "value": [0.5]}))
    with pytest.raises(ValueError, match="frame_id"):
        layers.Paths(points=pd.DataFrame({"player_id": [1], "x": [0.0], "y": [0.0]}))
    with pytest.raises(TypeError):
        layers.PerPlayer(values=[1.0, 2.0])
    for top in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="vmax"):
            layers.Surface(x=np.arange(2), y=np.arange(1), values=np.zeros((1, 2)), vmax=top)
    with pytest.raises(ValueError, match="both vx and vy"):
        layers.Paths(points=pd.DataFrame({"player_id": [1], "frame_id": [0], "x": [0.0],
                                          "y": [0.0], "vx": [1.0]}))


def test_a_two_sided_field_a_size_and_a_glyph_are_refused_where_a_renderer_could_not_draw_them():
    """Two roles name a two-sided field, so it is diverging and names its ends; a size is a share
    of each cell's area; a star is a point's glyph."""
    cells = {"x": np.arange(2), "y": np.arange(1), "values": np.zeros((1, 2))}
    with pytest.raises(ValueError, match="two-sided"):
        layers.Surface(**cells, style="danger|safe", ends=("Lowers it", "Raises it"))
    with pytest.raises(ValueError, match="two-sided"):
        layers.Surface(**cells, style="danger|safe", diverging=True)
    with pytest.raises(ValueError, match="size"):
        layers.Surface(**cells, size=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="share"):
        layers.Surface(**cells, size=np.full((1, 2), 1.5))
    with pytest.raises(TypeError, match="key"):
        layers.Surface(**cells, size=np.ones((1, 2)), key={"All": "1"})
    with pytest.raises(ValueError, match="glyph"):
        layers.Mark("line", np.zeros((2, 2)), glyph="star")
    two = layers.Surface(**cells, style="danger|safe", diverging=True, ends=("Lowers it",
                                                                            "Raises it"),
                         size=np.array([[np.nan, 0.5]]))
    assert two.ends == ("Lowers it", "Raises it")


def test_each_output_refuses_text_where_its_geometry_has_numbers():
    """A shape that fits is not enough: a renderer cannot place a word on the pitch. A mask is."""
    with pytest.raises(TypeError, match="single number"):
        layers.PerFrame(value="abc")
    with pytest.raises(TypeError, match="numbers"):
        layers.Surface(x=np.arange(2), y=np.arange(1), values=np.array([["a", "b"]]))
    with pytest.raises(TypeError, match="numbers"):
        layers.Mark(kind="point", xy=[["a", "b"]])
    with pytest.raises(TypeError, match="numbers"):
        layers.Paths(points=pd.DataFrame({"player_id": [1], "frame_id": [0], "x": ["a"],
                                          "y": [0.0]}))
    with pytest.raises(TypeError, match="numbers"):
        layers.Paths(points=pd.DataFrame({"player_id": [1], "frame_id": [0], "x": [0.0],
                                          "y": [0.0], "vx": ["fast"], "vy": [0.0]}))
    mask = layers.Surface(x=np.arange(2), y=np.arange(1), values=np.array([[True, False]]))
    assert mask.values.dtype == bool


@pytest.mark.parametrize("tag", ["moved", "guess"])
def test_an_output_cannot_tag_itself_moved_nor_carry_an_unknown_provenance(tag):
    """Only `run` marks an output moved, so a real frame never reads as a moved one."""
    class Tagged(BallDistance):
        def compute(self, ctx):
            return layers.PerFrame(value=1.0, provenance=tag)

    with pytest.raises(ValueError, match="provenance"):
        layers.run(Tagged(), _ctx())


def test_a_wrong_return_type_fails_in_the_layer_not_in_a_renderer():
    class Wrong(BallDistance):
        def compute(self, ctx):
            return {"not": "an output"}

    with pytest.raises(TypeError, match="returned dict"):
        layers.run(Wrong(), _ctx())


COUNT = """
            def compute(self, ctx):
                return layers.PerFrame(value=float(len(ctx.players)))
"""


def _install_plugin(root, package: str, layer_name: str, body: str = COUNT) -> None:
    """A package outside trackviz, as pip would leave it: its code and a dist-info whose entry
    point declares one layer, whose `compute` is `body`, indented as a method of the class."""
    (root / package).mkdir()
    (root / package / "__init__.py").write_text(textwrap.dedent(f'''
        from trackviz import layers

        class Toy(layers.Layer):
            name = "{layer_name}"
            citation = "a toy model"
            licence = "MIT"
            verdict = "IMPLEMENT"
            provenance = "derived"
            recomputes = False
{body}
    '''))
    dist = root / f"{package}-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text(f"[{layers.ENTRY_POINT_GROUP}]\n"
                                           f"{layer_name} = {package}:Toy\n")


def test_a_layer_from_another_package_is_found_through_its_entry_point(tmp_path, monkeypatch):
    _install_plugin(tmp_path, "toyplugin_found", "toy_count")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert "toy_count" in layers.available()
    (out,) = layers.run(layers.get("toy_count"), _ctx())
    assert isinstance(out, layers.PerFrame) and out.value == 2.0 and out.provenance == "derived"
    with pytest.raises(KeyError, match="no layer"):
        layers.get("nothing_by_this_name")


def test_a_plugin_may_give_no_card_and_the_cards_say_so(tmp_path, monkeypatch):
    """A layer from another package registers with no card, and `cards` lists it as carrying
    none beside the package's own, each with its citation, licence, verdict and tests."""
    _install_plugin(tmp_path, "toyplugin_cardless", "toy_cardless")
    monkeypatch.syspath_prepend(str(tmp_path))
    found = layers.available()
    assert found["toy_cardless"].pinned_by == ()
    blocks = dict(block.split("\n", 1) for block in layers.cards().split("\n\n"))
    assert set(blocks) == set(found) and "no validation card" in blocks["toy_cardless"]
    for name, cls in found.items():
        for said in (cls.citation, cls.licence, cls.verdict, *cls.pinned_by):
            assert said in blocks[name], (name, said)


def test_the_command_prints_every_registered_layer_s_card():
    """`python -m trackviz.layers` prints what `cards` returns, and nothing else."""
    run = subprocess.run([sys.executable, "-m", "trackviz.layers"], capture_output=True,
                         text=True, check=True)
    assert run.stdout.rstrip("\n") == layers.cards()


def _install_xregain(root, monkeypatch) -> None:
    """tests/plugins/xregain as pip would leave it: its module on the path and a dist-info that
    declares the entry points its own pyproject.toml declares."""
    import tomllib
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text())["project"]
    dist = root / f"{project['name'].replace('-', '_')}-{project['version']}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {project['name']}\n"
                                   f"Version: {project['version']}\n")
    (dist / "entry_points.txt").write_text("".join(
        f"[{group}]\n" + "".join(f"{name} = {target}\n" for name, target in points.items())
        for group, points in project["entry-points"].items()))
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(PLUGIN))


@requires_data
def test_a_model_from_another_package_draws_its_figure_through_its_entry_point(tmp_path,
                                                                               monkeypatch):
    """The toy xRegain of tests/plugins/xregain, a package no line of trackviz names, found by the
    entry point its pyproject declares and drawn by `canvas.figure` at the counter-press of frame
    4511 of 1996435: its ghost positions as tiles of two roles, sized only where he reaches them
    with Pressing Intensity's floor of chance or more, the ideal one a star of ten corners on the
    reachable cell of the highest value, the presser ringed, and each keyed in the legend."""
    pytest.importorskip("unravel")                       # the toy model reads Pressing Intensity
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon

    from trackviz import pressing
    from trackviz.scene import Scene
    from trackviz.viz import canvas
    _install_xregain(tmp_path, monkeypatch)
    assert "xregain" in layers.available()
    scene = Scene.load(1996435)
    lay = layers.get("xregain")
    tiles, star, ring = layers.run(lay, scene.at(4511))
    ev = scene.events
    (presser,) = ev.loc[(ev["event_subtype"] == "counter_press")
                        & (ev["frame_start"] == 4511), "player_id"]
    assert tiles.style == "danger|safe" and tiles.size is not None
    drawn = np.isfinite(tiles.values)
    assert drawn.any() and (tiles.size[drawn] >= pressing.FLOOR).all()
    assert np.isnan(tiles.size[~drawn]).all()
    at = star.marks[0].xy[0]
    (i,), (j,) = np.flatnonzero(np.isclose(tiles.y, at[1])), np.flatnonzero(np.isclose(tiles.x,
                                                                                       at[0]))
    near = drawn & (np.nan_to_num(tiles.size) >= 0.5)
    assert near[i, j] and tiles.values[i, j] == tiles.values[near].max()
    assert star.marks[0].glyph == "star" and ring.values.to_dict() == {presser: True}
    c = canvas.figure(scene, 4511, [lay], legend="side")
    try:
        assert any(isinstance(a, PolyCollection) for a in c.ax.collections)
        assert any(isinstance(p, Polygon) and len(p.get_xy()) == 11 for p in c.ax.patches)
        legend = " ".join(x.get_text() for x in c.legend.ax.texts)   # a key's lines in order
        for words in ("Pressure from where the presser could stand", "Ideal ghost position",
                      "Most pressure within reach", "Presser evaluated"):
            assert words in legend
    finally:
        plt.close(c.fig)


@requires_data
def test_a_plugin_s_layer_is_drawn_for_whom_it_is_asked_as_the_package_s_are(tmp_path,
                                                                              monkeypatch):
    """The toy xRegain at 4511, drawn for its presser and for the other team: the presser's ring
    goes by its player, on for him and off for them, while the tiles, the model's field, and the
    star, a mark of no team, are drawn either way, with no line of trackviz naming the plugin."""
    pytest.importorskip("unravel")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon

    from trackviz.scene import Scene
    from trackviz.viz import canvas, per_player
    _install_xregain(tmp_path, monkeypatch)
    scene = Scene.load(1996435)
    lay = layers.get("xregain")
    *_, ring = layers.run(lay, scene.at(4511))
    (presser,) = ring.values.index
    team = scene.at(4511).players.set_index("player_id")["team"]
    other = "away" if team[presser] == "home" else "home"
    rings = []
    real = per_player.draw

    def draw(ax, o, *args, **kwargs):
        rings.append(set(o.values.index))
        return real(ax, o, *args, **kwargs)
    monkeypatch.setattr(per_player, "draw", draw)
    for form, drawn in (({int(presser)}, {presser}), (other, set())):
        c = canvas.figure(scene, 4511, [lay], legend="side", who=form)
        try:
            assert rings == [drawn]
            assert any(isinstance(a, PolyCollection) for a in c.ax.collections)
            assert any(isinstance(p, Polygon) and len(p.get_xy()) == 11 for p in c.ax.patches)
        finally:
            plt.close(c.fig)
            rings.clear()


def test_a_plugin_cannot_take_a_name_already_used(tmp_path, monkeypatch):
    monkeypatch.setattr(layers, "_BUILT_IN", {})
    layers.register(BallDistance)
    _install_plugin(tmp_path, "toyplugin_clash", "ball_distance")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match="already taken"):
        layers.available()


def test_every_output_carries_a_count_only_as_a_whole_number_of_events():
    """A count is how many events an output draws, which the legend keys it by: a whole number,
    0 or more, on any of the six types; a fraction, a negative, a boolean or a word is refused."""
    paths = pd.DataFrame({"player_id": [1], "frame_id": [0], "x": [0.0], "y": [0.0]})
    built = [layers.PerFrame(value=1.0, count=0), layers.Paths(points=paths, count=np.int64(3)),
             layers.Marks(marks=(), count=12)]
    assert [o.count for o in built] == [0, 3, 12]
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="count"):
            layers.Marks(marks=(), count=bad)
        with pytest.raises(ValueError, match="count"):
            layers.Surface(x=np.arange(2), y=np.arange(1), values=np.zeros((1, 2)), count=bad)
