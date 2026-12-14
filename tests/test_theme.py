"""viz/theme.py: presets, type, logo, colour maps, line styles, and matplotlib's settings applied
only inside a `with` block."""
import subprocess
import sys
from typing import get_args

import numpy as np
import pytest

from trackviz import style
from trackviz.layers import Provenance
from trackviz.viz import Theme, current
from trackviz.viz.theme import BODY_PT, CONTEXTS


def test_a_preset_is_its_palette_and_any_field_changes_on_a_copy():
    t = Theme.preset("skillcorner", "light", focus="#ff8c00")
    assert t.palette.name == "skillcorner" and t.palette.mode == "light"
    assert t.colour("options") == "#ff8c00"
    bigger = t.but(size=12)
    assert bigger.size == 12 and t.size == 11 and bigger.palette is t.palette


def test_each_kind_of_text_takes_its_family_weight_and_size_from_the_scale():
    t = Theme(size=10)
    title, body, chip, caption = (t.font(k) for k in ("title", "body", "chip", "caption"))
    assert title["family"][0] == "Chakra Petch" and title["weight"] == 700
    assert title["size"] == pytest.approx(10 * 24 / 13) and body["size"] == 10
    assert body["family"][0] == "Inter" and caption["color"] == t.palette.mute
    assert title["style"] == "normal" and chip["color"] == t.palette.ink
    assert t.text("chip", "A-League 2024/25") == "A-LEAGUE 2024/25"
    assert t.text("title", "Klimala's goal") == "Klimala's goal"
    sc = Theme.preset("skillcorner")
    assert sc.font("title")["style"] == "italic" and sc.font("label")["style"] == "normal"
    assert sc.palette.display[:2] == ("Shentox", "Chakra Petch")
    from matplotlib import font_manager
    known = {f.name for f in font_manager.fontManager.ttflist}
    assert set(sc.font("title")["family"]) <= known and "Chakra Petch" in sc.font("title")["family"]


def test_a_preset_takes_font_families_by_keyword_and_each_kind_of_text_reads_its_own():
    """display= reaches every kind of text the scale sets in the display face, text= every other,
    and title_italic= the title's slant; DejaVu ships with matplotlib, so it is always found."""
    t = Theme.preset("trackviz", display="DejaVu Sans", text=("DejaVu Serif", "Inter"),
                     title_italic=True)
    assert {spec.family for spec in style.TYPE.values()} == {"display", "text"}
    for kind, spec in style.TYPE.items():
        want = "DejaVu Sans" if spec.family == "display" else "DejaVu Serif"
        assert t.font(kind)["family"][0] == want
    assert t.font("title")["style"] == "italic" and t.font("body")["style"] == "normal"


def test_a_font_file_of_one_s_own_lets_the_palette_name_its_family(tmp_path):
    """A copy of the shipped Inter under a family no installed font has: the theme passes over it
    without its file, and sets the display face in it with the file."""
    from fontTools.ttLib import TTFont
    font = TTFont(next(p for p in style.font_paths() if p.endswith("Inter-Regular.ttf")))
    for record in font["name"].names:
        if record.nameID in (1, 4, 16):
            record.string = "Trackviz Test Sans"
        elif record.nameID == 6:
            record.string = "TrackvizTestSans"
    path = tmp_path / "test-sans.ttf"
    font.save(path)
    t = Theme.preset(display=("Trackviz Test Sans", "Inter"))
    assert t.font("title")["family"] == ["Inter"]
    own = t.but(fonts=path)
    assert own.fonts == (str(path),) and own.font("title")["family"][0] == "Trackviz Test Sans"


def test_a_theme_reads_from_toml_files_each_over_the_ones_before(tmp_path):
    """A club's file, then a figure's: the preset, a colour, a font family, a medium, matplotlib's
    settings merged key by key, and a logo read against the folder of the file that names it."""
    club = tmp_path / "club"
    club.mkdir()
    (club / "theme.toml").write_text(
        'name = "skillcorner"\nmode = "light"\nlogo = "crest.png"\ncredit = "Club analysis"\n'
        '[colours]\nfocus = "#ff8c00"\n[rc]\n"savefig.transparent" = true\n')
    (tmp_path / "talk.toml").write_text(
        'context = "talk"\ntext = ["DejaVu Sans", "Inter"]\n[rc]\n"axes.linewidth" = 2\n')
    t = Theme.load(club / "theme.toml", tmp_path / "talk.toml")
    assert (t.palette.name, t.palette.mode, t.chip) == ("skillcorner", "light", "chamfer")
    assert t.colour("options") == "#ff8c00" and t.palette.text == ("DejaVu Sans", "Inter")
    assert t.logo == str(club / "crest.png") and t.credit == "Club analysis"
    assert t.size == BODY_PT * CONTEXTS["talk"]
    assert t.rc == {"savefig.transparent": True, "axes.linewidth": 2}
    (tmp_path / "typo.toml").write_text("colour = 3\n")
    with pytest.raises(KeyError, match="colour"):
        Theme.load(tmp_path / "typo.toml")


def test_a_medium_scales_the_body_the_figures_are_measured_at():
    assert Theme().context("notebook").size == Theme().size == BODY_PT
    for medium, k in CONTEXTS.items():
        assert Theme.preset("skillcorner").context(medium).size == pytest.approx(BODY_PT * k)
    assert CONTEXTS["paper"] < 1 < CONTEXTS["talk"] < CONTEXTS["poster"]
    with pytest.raises(KeyError, match="poster"):
        Theme().context("slides")


def test_dashed_means_not_real_and_nothing_else():
    assert set(Theme.linestyle(p) == "solid" for p in get_args(Provenance)) == {True, False}
    for p in get_args(Provenance):
        assert (Theme.linestyle(p) != "solid") == (p in ("estimated", "moved"))


def test_the_logo_follows_the_mode_or_is_left_out():
    dark, light = Theme.preset(mode="dark"), Theme.preset(mode="light")
    a, b = dark.logo_image(), light.logo_image()
    assert a.shape[2] == b.shape[2] == 4 and a[..., 3].max() == 255
    assert a.shape != b.shape                  # the dark one keeps its glow
    for img in (a, b):                         # cropped: something drawn on every edge
        assert img[0, :, 3].max() > 2 and img[-1, :, 3].max() > 2
        assert img[:, 0, 3].max() > 2 and img[:, -1, 3].max() > 2
    assert dark.but(logo=False).logo_image() is None


def test_colour_maps_come_from_the_palette():
    t = Theme()
    seq = t.sequential("vision")
    assert seq.N == 256 and np.allclose(seq(1.0)[:3], style.srgb([t.colour("vision")])[0],
                                        atol=1e-3)
    div = t.diverging("#6cace4", "#d71920")
    assert np.allclose(div(0.5)[:3], style.srgb([t.palette.stage])[0], atol=0.01)
    assert t.casing("pressure", "turf") in style.INKS and t.casing("runs") is None


def test_a_muted_theme_is_the_same_theme_halfway_to_the_stage_and_uncased():
    """The secondary layer's theme: its colours `style.muted`'s, no casing where the full one
    cases, and the logo, type and credit untouched."""
    t = Theme.preset("trackviz", "light", danger="#ff2d2d").but(size=12)
    m = t.muted()
    assert m.palette == style.muted(t.palette) and m.palette.fade == style.MUTE
    assert m.colour("pressure") == style.mix("#ff2d2d", t.palette.stage, style.MUTE)
    assert t.casing("space") in style.INKS and m.casing("space") is None
    assert m.case("#e19000", "#ffffff") is None and t.case("#e19000", "#ffffff") == style.INKS[1]
    assert (m.size, m.logo, m.credit, m.chip) == (t.size, t.logo, t.credit, t.chip)
    assert t.palette.fade == 0


def test_the_settings_hold_inside_the_block_and_are_undone_after():
    import matplotlib
    before = {k: matplotlib.rcParams[k] for k in ("figure.facecolor", "font.sans-serif")}
    outer, inner = Theme.preset("trackviz", "dark"), Theme.preset("skillcorner", "light")
    assert current().palette.name == "trackviz"
    with outer:
        assert matplotlib.rcParams["figure.facecolor"] == outer.palette.stage
        assert current() is outer and current(inner) is inner
        with inner:
            assert current() is inner
            assert matplotlib.rcParams["figure.facecolor"] == inner.palette.stage
        assert current() is outer
        assert matplotlib.rcParams["savefig.bbox"] is None
        assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert {k: matplotlib.rcParams[k] for k in before} == before


def test_settings_of_one_s_own_go_over_the_theme_s_and_are_undone_after():
    import matplotlib
    t = Theme(rc={"savefig.transparent": True, "font.size": 9})
    before = matplotlib.rcParams["savefig.transparent"]
    with t:
        assert matplotlib.rcParams["savefig.transparent"] is True
        assert matplotlib.rcParams["font.size"] == 9 and Theme().rcparams()["font.size"] == 11
        assert matplotlib.rcParams["figure.facecolor"] == t.palette.stage
    assert matplotlib.rcParams["savefig.transparent"] == before
    with pytest.raises(KeyError, match="no.such"), Theme(rc={"no.such": 1}):
        pass


def test_a_figure_drawn_in_the_theme_saves_at_its_size_in_its_fonts(tmp_path):
    """The title resolves to the shipped Chakra Petch Bold (or the same face installed), and the
    PNG is the figure's size times the theme's dpi, since savefig.bbox is None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    theme = Theme(dpi=100)
    with theme:
        fig = plt.figure(figsize=(4, 2))
        title = fig.text(0.05, 0.6, "Sydney control the space", **theme.font("title"))
        fig.savefig(tmp_path / "f.png")
        path = font_manager.findfont(title.get_fontproperties(), fallback_to_default=False)
        plt.close(fig)
    face = font_manager.get_font(path)
    assert face.family_name == "Chakra Petch" and face.style_name == "Bold"
    import PIL.Image
    with PIL.Image.open(tmp_path / "f.png") as png:
        assert png.size == (400, 200)


def test_importing_the_theme_leaves_matplotlib_alone():
    code = ("import sys, trackviz.viz; "
            "print(any(m.split('.')[0] == 'matplotlib' for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
