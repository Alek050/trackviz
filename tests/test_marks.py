"""viz/marks.py: marks read off the rendered pixels and the drawn artists, never off the numbers
that place them: a polygon's fill in its team's shirt at one lightness with both teams, its edge
over the pitch's lines, a line as wide as LINE_M, the dashes of what is not real, a word as a tag
centred on its point, the keys, and a layer from another package drawn as it returns."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from test_layers import _install_plugin  # noqa: E402
from trackviz import layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.kitcolours import Kit  # noqa: E402
from trackviz.viz import Theme, canvas, furniture, marks  # noqa: E402
from trackviz.viz.pitch import points_per_metre  # noqa: E402

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {"home_team": {"short_name": "Sydney FC"},
                               "away_team": {"short_name": "Adelaide"}})
CTX = layers.Context(MATCH, pd.Series({"frame_id": 0}), pd.DataFrame())
KITS = {"home": Kit.from_colours("#60afff", "#0000a0", "test"),
        "away": Kit.from_colours("#ffff00", "#ff0000", "test")}
DPI = 150
TOL = 3.5     # 8-bit levels, as the surface's tests measure the canvas's rounding


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []

    def make(legend=False):
        c = canvas.canvas(105, 68, "x", legend=legend, theme=Theme(dpi=DPI))
        c.fig.set_dpi(DPI)
        made.append(c)
        return c

    yield make
    for c in made:
        plt.close(c.fig)


def _pixels(c, points, ax=None) -> np.ndarray:
    c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(float)
    px = (ax or c.ax).transData.transform(np.asarray(points, float))
    return np.array([img[int(img.shape[0] - y), int(x)] for x, y in px])


def _over(colour: str, alpha: float, under: str) -> np.ndarray:
    return 255 * (alpha * style.srgb([colour])[0] + (1 - alpha) * style.srgb([under])[0])


def _cells() -> layers.Marks:
    """Two squares 20 m across, the home team's left of the halfway line and the away team's
    right of it, clear of every marking but the halfway line between them."""
    sq = np.array([(0, 0), (20, 0), (20, 20), (0, 20)], float)
    return layers.Marks(marks=(layers.Mark("polygon", sq + (-20, 5), team="home"),
                               layers.Mark("polygon", sq + (0, 5), team="away")), style="kit")


def test_a_polygon_is_its_teams_shirt_at_one_lightness_over_the_stage(figure):
    c = figure()
    p = c.theme.palette
    marks.draw(c.ax, _cells(), CTX, KITS, c.theme)
    home, away = _pixels(c, [(-10.0, 18.0), (10.0, 18.0)])
    left, right = style.team_ends(KITS["away"].shirt, KITS["home"].shirt, p)
    assert np.abs(home - _over(right, marks.FILL_ALPHA, p.stage)).max() < TOL
    assert np.abs(away - _over(left, marks.FILL_ALPHA, p.stage)).max() < TOL


def test_a_muted_theme_draws_the_shirts_halfway_to_the_stage_and_cases_no_line(figure):
    """A secondary layer: each shirt moved as `Palette.tone` moves it, and a line the full theme
    cases on the light stage drawn without its ink."""
    m = Theme().muted()
    left, right = style.team_ends(KITS["away"].shirt, KITS["home"].shirt, m.palette)
    assert marks.colours(_cells(), KITS, m) == [m.palette.tone(right), m.palette.tone(left)]
    light = Theme.preset("trackviz", "light")
    line = layers.Marks(marks=(layers.Mark("line", np.array([(-30.0, 20.0), (-5.0, 20.0)])),),
                        style="space")
    c = figure()
    assert style.casing(light.colour("space"), light.palette.stage)
    assert len(marks.draw(c.ax, line, CTX, theme=light)) == 2
    assert len(marks.draw(c.ax, line, CTX, theme=light.muted())) == 1


def test_a_polygon_is_edged_over_the_pitchs_lines(figure):
    """The two squares' shared edge lies on the halfway line: the edge, not the chalk, shows. Read
    at twice the dpi, where the edge spans 3.7 pixels of the figure with no legend; at DPI it spans
    1.85 and the pixel read takes in the fill beside it."""
    c = figure()
    c.fig.set_dpi(2 * DPI)
    marks.draw(c.ax, _cells(), CTX, KITS, c.theme)
    (edge,) = _pixels(c, [(0.0, 15.0)])
    shown = marks.colours(_cells(), KITS, c.theme)[1]
    assert np.abs(edge - _over(shown, 1.0, c.theme.palette.stage)).max() < 2 * TOL


def test_a_line_is_line_m_wide_and_dashed_when_not_real(figure):
    """Read across a horizontal line on the rendered pixels: as many pixels as LINE_M of pitch."""
    c = figure()
    colour = c.theme.colour("offside_line")
    line = layers.Marks(marks=(layers.Mark("line", np.array([(-30.0, 20.0), (-5.0, 20.0)])),),
                        style="offside_line")
    marks.draw(c.ax, line, CTX, theme=c.theme)
    per_px = points_per_metre(c.ax) * DPI / 72
    ys = 20.0 + np.arange(-1.0, 1.0, 1 / per_px)
    col = _pixels(c, [(-20.0, y) for y in ys])
    on = np.abs(col - _over(colour, 1.0, c.theme.palette.stage)).max(1) < 40
    assert on.sum() / per_px == pytest.approx(marks.LINE_M, abs=1.5 / per_px)
    est = layers.Marks(marks=line.marks, style="offside_line", provenance="estimated")
    arts = marks.draw(c.ax, est, CTX, theme=c.theme)
    assert all(a.get_linestyle() != "-" for a in arts)


def _extent(c, artist) -> tuple[np.ndarray, float, float]:
    """A drawn artist's middle, width and height in metres, read off its window extent."""
    c.fig.canvas.draw()
    box = c.ax.transData.inverted().transform(artist.get_window_extent().get_points())
    return box.mean(0), *np.ptp(box, axis=0)


def test_a_label_is_a_tag_centred_on_its_point_turned_by_its_angle(figure):
    """The viewer's tag: a box in the mark's colour with its middle on the point, its letters in
    black or white, whichever reads on it; turned a quarter, it stands taller than wide about the
    same point."""
    c = figure()
    colour = c.theme.colour("offside_line")
    word = layers.Marks(marks=(layers.Mark("label", np.array([(12.0, -8.0)]), text="At the pass"),),
                        style="offside_line")
    box, letters = marks.draw(c.ax, word, CTX, theme=c.theme)
    middle, w, h = _extent(c, box)
    assert middle == pytest.approx((12.0, -8.0), abs=0.05) and w > h
    assert box.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([colour])[0]))
    assert letters.get_facecolor()[:3] == pytest.approx(tuple(style.srgb(
        [max(furniture.TAG_INKS, key=lambda i: style.contrast(colour, i))])[0]))
    turned = layers.Marks(marks=(layers.Mark("label", np.array([(30.0, 0.0)]), text="Width 50 m",
                                             angle=-90.0),), style="offside_line")
    box, _ = marks.draw(c.ax, turned, CTX, theme=c.theme)
    middle, w, h = _extent(c, box)
    assert middle == pytest.approx((30.0, 0.0), abs=0.05) and h > w


def test_a_star_is_five_pointed_one_point_up_with_the_dots_area_and_keyed_as_a_star(figure):
    """Read off the drawn polygon, in metres: ten corners about the point, the first straight up,
    the area a dot's, pi (POINT_M / 2)^2, filled in the role's colour; its key a star in the
    words the mark carries."""
    c = figure(legend=True)
    at = np.array([(20.0, -15.0)])
    starred = layers.Marks(marks=(layers.Mark("point", at, text="Ideal position", glyph="star"),),
                           style="safe")
    (star,) = marks.draw(c.ax, starred, CTX, theme=c.theme)
    xy = star.get_path().transformed(star.get_transform() - c.ax.transData).vertices[:10] - at
    area = 0.5 * abs(xy[:, 0] @ np.roll(xy[:, 1], -1) - xy[:, 1] @ np.roll(xy[:, 0], -1))
    assert area == pytest.approx(np.pi * (marks.POINT_M / 2) ** 2)
    assert xy[0, 0] == pytest.approx(0.0, abs=1e-9) and xy[0, 1] > 0
    assert np.hypot(*xy[::2].T) == pytest.approx(np.hypot(*xy[0]))
    assert star.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([c.theme.colour("safe")])[0]))
    marks.key(c.legend, starred, CTX, None, "Ghost positions", c.theme)
    assert [x.get_text() for x in c.legend.ax.texts] == ["Ghost positions", "Ideal position"]
    (key,) = c.legend.ax.patches
    assert len(key.get_xy()) == 11          # ten corners, the path closed


def test_the_kit_style_needs_its_teams(figure):
    c = figure()
    with pytest.raises(ValueError, match="kits"):
        marks.draw(c.ax, _cells(), CTX, None, c.theme)
    no_team = layers.Marks(marks=(layers.Mark("polygon", np.eye(3)[:, :2]),), style="kit")
    with pytest.raises(ValueError, match="team"):
        marks.draw(c.ax, no_team, CTX, KITS, c.theme)


def test_the_kit_keys_are_a_patch_per_team_named_by_the_sheet(figure):
    c = figure(legend=True)
    marks.key(c.legend, _cells(), CTX, KITS, "Dominant regions", c.theme)
    texts = [t.get_text() for t in c.legend.ax.texts]
    assert texts == ["Dominant regions", "Sydney FC", "Adelaide"]
    assert len(c.legend.ax.patches) == 2


def test_a_lines_key_reads_the_words_its_marks_carry_else_the_headings(figure):
    xy = np.array([(-30.0, 20.0), (-5.0, 20.0)])
    worded = layers.Marks(marks=(layers.Mark("line", xy, text="Head direction, measured"),),
                          style="vision")
    c = figure(legend=True)
    marks.key(c.legend, worded, CTX, None, "Field of view", c.theme)
    assert [t.get_text() for t in c.legend.ax.texts] == ["Field of view",
                                                         "Head direction, measured"]
    bare = layers.Marks(marks=(layers.Mark("line", xy),), style="vision")
    c = figure(legend=True)
    marks.key(c.legend, bare, CTX, None, "Offside", c.theme)
    assert [t.get_text() for t in c.legend.ax.texts] == ["Offside", "Offside"]


def test_a_layer_from_another_package_draws_as_the_marks_it_returns(tmp_path, monkeypatch,
                                                                    figure):
    _install_plugin(tmp_path, "toyplugin_marks", "toy_marks", body="""
            def compute(self, ctx):
                import numpy as np
                sq = np.array([(-30.0, -25.0), (-10.0, -25.0), (-10.0, -5.0), (-30.0, -5.0)])
                return layers.Marks(marks=(layers.Mark("polygon", sq),), style="vision")
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    (out,) = layers.run(layers.get("toy_marks"), CTX)
    c = figure()
    marks.draw(c.ax, out, CTX, theme=c.theme)
    (inside,) = _pixels(c, [(-20.0, -15.0)])
    p = c.theme.palette
    assert np.abs(inside - _over(p["vision"], marks.FILL_ALPHA, p.stage)).max() < TOL


def test_an_arrow_ends_in_the_velocity_s_arrow_at_its_last_point_and_is_keyed_as_one(figure):
    """Read off the drawn polygon, in metres: a two-point arrow is the velocity's arrow from its
    first point to its tip on the last, its shaft a line's width; one of three points draws its
    first stretch as a line and its last as the arrow; not real, it is an outline; its key is the
    legend's arrow in the words its marks carry."""
    from trackviz.viz import paths
    c = figure(legend=True)
    two = layers.Marks(marks=(layers.Mark("arrow", np.array([(-30.0, 20.0), (-10.0, 20.0)]),
                                          text="Pass"),), style="options")
    (arrow,) = marks.draw(c.ax, two, CTX, theme=c.theme)
    xy = arrow.get_path().transformed(arrow.get_transform() - c.ax.transData).vertices
    assert xy[:, 0].max() == pytest.approx(-10.0) and xy[:, 0].min() == pytest.approx(-30.0)
    assert xy[0, 1] - xy[6, 1] == pytest.approx(paths.ARROW_M[0])
    assert paths.ARROW_M[0] == marks.LINE_M
    bent = layers.Marks(marks=(layers.Mark("arrow", np.array([(-30.0, 0.0), (-20.0, 0.0),
                                                              (-20.0, -10.0)])),),
                        style="options", provenance="estimated")
    arts = marks.draw(c.ax, bent, CTX, theme=c.theme)
    (line,) = [a for a in arts if hasattr(a, "get_xydata")]
    assert line.get_xydata().tolist() == [[-30.0, 0.0], [-20.0, 0.0]]
    (outline,) = [a for a in arts if hasattr(a, "get_xy")]
    assert outline.get_fill() is False
    marks.key(c.legend, two, CTX, None, "Passes", c.theme)
    assert [t.get_text() for t in c.legend.ax.texts] == ["Passes", "Pass"]
    with pytest.raises(ValueError, match="arrow"):
        layers.Mark("arrow", np.array([(0.0, 0.0)]))


def test_a_disc_is_a_token_wide_holding_its_number_in_the_ink_that_reads_and_keyed_so(figure):
    """A disc is TOKEN_M across in its team's shirt as the marks draw it, its number centred on
    it by its ink in black or white, whichever reads on the shirt; its key holds the first
    disc's number; only a disc holds a number, and a disc always does."""
    from matplotlib.patches import Circle, PathPatch
    c = figure(legend=True)
    discs = layers.Marks(marks=(layers.Mark("point", np.array([(12.0, -8.0)]), glyph="disc",
                                            number="10", team="home", text="Shirt number"),),
                         style="kit")
    disc, number = marks.draw(c.ax, discs, CTX, KITS, c.theme)
    shirt = marks.colours(discs, KITS, c.theme)[0]
    assert isinstance(disc, Circle) and disc.get_radius() == pytest.approx(marks.TOKEN_M / 2)
    assert disc.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([shirt])[0]))
    best = max(furniture.TAG_INKS, key=lambda i: style.contrast(shirt, i))
    assert isinstance(number, PathPatch)
    assert number.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([best])[0]))
    ink = number.get_path().transformed(number.get_transform() - c.ax.transData).get_extents()
    assert ((ink.x0 + ink.x1) / 2, (ink.y0 + ink.y1) / 2) == pytest.approx((12.0, -8.0),
                                                                          abs=1e-6)
    marks.key(c.legend, discs, CTX, KITS, "Numbers", c.theme)
    assert [t.get_text() for t in c.legend.ax.texts] == ["Numbers", "Shirt number"]
    for bad in ({"glyph": "disc"}, {"number": "9"}):
        with pytest.raises(ValueError, match="number"):
            layers.Mark("point", np.array([(0.0, 0.0)]), **bad)
