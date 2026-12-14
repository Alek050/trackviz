"""viz/surface.py: a field read off the rendered pixels, never off the numbers that place it: each
cell in the colour and opacity its value takes, over the stage and over the turf, the two ends in
the teams' shirts at one lightness and nothing where no team leads, every step of the value the
same CIEDE2000 difference over what the field sits on, clipped to the pitch and under its lines,
Crameri's map where the kits cannot carry it, both halfway to the stage in a muted theme, a field
that is not a share at full strength at its vmax, the legend's bar as the pitch reads it, and a
layer from another package drawn as it returns."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from test_layers import _install_plugin  # noqa: E402
from trackviz import layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.kitcolours import Kit  # noqa: E402
from trackviz.viz import Theme, canvas, pitch, surface  # noqa: E402

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})
CTX = layers.Context(MATCH, pd.Series({"frame_id": 0}), pd.DataFrame())
KITS = {"home": Kit.from_colours("#60afff", "#0000a0", "test"),
        "away": Kit.from_colours("#ffff00", "#ff0000", "test")}
DPI = 150
X, Y = np.arange(-52.5, 52.6, 1.0), np.arange(-34.0, 34.1, 1.0)
# Five bands of value along x, each read at its middle on y = 25, clear of every marking and on a
# light stripe of the turf (stripes 2, 6, 10, 14 and 18 of 5.25 m from the left goal line)
BANDS = ((-30.0, 1.0), (-10.0, 0.75), (10.0, 0.5), (30.0, 0.25), (np.inf, 0.0))
AT = {1.0: -40.0, 0.75: -18.0, 0.5: 2.5, 0.25: 23.0, 0.0: 44.0}
READ_Y = 25.0
# in 8-bit levels: at this DPI the cells sit at most 2.6 off their colour, from the colour map's
# 256 rows and the canvas's rounding
TOL = 3.5


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []

    def make(legend=False, turf=False, **kw):
        c = canvas.canvas(105, 68, "x", legend=legend, turf=turf, theme=Theme(dpi=DPI), **kw)
        c.fig.set_dpi(DPI)
        made.append(c)
        return c

    yield make
    for c in made:
        plt.close(c.fig)


def _banded(**kw) -> layers.Surface:
    edges = np.array([b for b, _ in BANDS])
    values = np.array([v for _, v in BANDS])[np.searchsorted(edges, X, side="right")]
    return layers.Surface(x=X, y=Y, values=np.tile(values, (len(Y), 1)),
                          **({"diverging": True, "teams": ("away", "home"), "style": "kit"} | kw))


def _pixels(c, points, ax=None) -> np.ndarray:
    """The rendered RGB, 0 to 255, at each (x, y) in the axes' data units."""
    c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(float)
    px = (ax or c.ax).transData.transform(np.asarray(points, float))
    return np.array([img[int(img.shape[0] - y), int(x)] for x, y in px])


def _over(colour: str | np.ndarray, alpha: float, under: str) -> np.ndarray:
    """`colour` at `alpha` over `under`, in 8-bit levels, as the canvas composes it."""
    rgb = style.srgb([colour])[0] if isinstance(colour, str) else colour
    return 255 * (alpha * rgb + (1 - alpha) * style.srgb([under])[0])


def _row(table: np.ndarray, value: float) -> np.ndarray:
    """The row of an (n, 4) colour table matplotlib draws `value`, in [0, 1], in."""
    return table[min(int(value * len(table)), len(table) - 1)]


@pytest.mark.parametrize("on", ["stage", "turf"])
def test_each_cell_takes_its_values_colour_and_opacity(figure, on):
    """Value 1 is the home shirt and 0 the away shirt, both moved to one lightness, at the top
    opacity; 0.75 and 0.25 are the same shirts at the opacity the table gives them; 0.5 leaves
    the surface as it was."""
    c = figure(turf=on == "turf")
    p = c.theme.palette
    surface.draw(c.ax, _banded(), CTX, KITS, c.theme, surface=on)
    got = _pixels(c, [(AT[v], READ_Y) for _, v in BANDS])
    under = p.surfaces[on]
    away, home = style.team_ends(KITS["away"].shirt, KITS["home"].shirt, p)
    low, high = surface.ALPHA
    table = surface.table(_banded(), KITS, c.theme, on)
    three, one = _row(table, 0.75), _row(table, 0.25)
    assert np.allclose(three[:3], style.srgb([home])[0]) and np.allclose(one[:3],
                                                                         style.srgb([away])[0])
    want = [_over(home, high, under), _over(home, three[3], under), _over(under, low, under),
            _over(away, one[3], under), _over(away, high, under)]
    assert np.abs(got - np.array(want)).max() < TOL


@pytest.mark.parametrize("name", list(style.PRESETS))
@pytest.mark.parametrize("mode", ["dark", "light"])
def test_each_step_of_a_field_looks_the_same_over_what_it_sits_on(name, mode):
    """A one-team field in each surface role, a two-team field in the kits and in Crameri's map,
    at full strength and muted: laid over the stage, or the turf's either stripe, every step of
    the table is the same CIEDE2000 difference, each half of a two-team field from its middle
    out (Crameri et al. 2020's measure, which `docs/research/checks/design_audit.py` reads as
    M1). The field is gone where it says nothing and at the top opacity where it says
    everything."""
    grey = {side: Kit.from_colours("#808080", "#000000", "test") for side in ("home", "away")}
    fields = [(_one(r), None) for r in ("space", "dangerous_space", "vision", "obso")]
    fields += [(_banded(), kits) for kits in (KITS, grey)]
    for t in (Theme.preset(name, mode), Theme.preset(name, mode).muted()):
        p = t.palette
        for on in (s for s in p.surfaces if s != "panel"):
            for field, kits in fields:
                table = surface.table(field, kits, t, on)
                lab = style.lab_rgb(table[:, 3:] * table[:, :3]
                                    + (1 - table[:, 3:]) * style.srgb([p.surfaces[on]])[0])
                d = style.ciede2000(lab[:-1], lab[1:])
                for half in ((d[:127], d[128:]) if field.diverging else (d,)):
                    assert half.std() / half.mean() < 0.01, (name, mode, on, field.style)
                ends = table[[0, -1], 3]
                assert np.allclose(ends, (surface.ALPHA[1],) * 2 if field.diverging
                                   else surface.ALPHA)
                if field.diverging:
                    assert surface.table(field, kits, t, on, n=257)[128, 3] == surface.ALPHA[0]


def _one(role: str) -> layers.Surface:
    """A one-team field in `role`, enough for its colour table."""
    return layers.Surface(x=X[:2], y=Y[:2], values=np.zeros((2, 2)), style=role)


def _two() -> layers.Surface:
    """A two-sided field, "danger|safe", enough for its colour table."""
    return layers.Surface(x=X[:2], y=Y[:2], values=np.zeros((2, 2)), diverging=True,
                          style="danger|safe", ends=("Lowers it", "Raises it"))


@pytest.mark.parametrize("name", list(style.PRESETS))
@pytest.mark.parametrize("mode", ["dark", "light"])
def test_a_two_sided_field_is_each_roles_colour_as_strong_as_a_colour_blind_reader_allows(
        name, mode):
    """Over every surface it sits on: the palette's red below the middle and its green above, as
    they are, in even CIEDE2000 steps from the middle out and nothing at it; the side that stands
    out less ends at the top opacity, and the other where it stands out as much or, before that,
    where its end comes within CVD_TARGET of the other's for a protan or a deutan reader."""
    t = Theme.preset(name, mode)
    p = t.palette
    for on in (s for s in p.surfaces if s != "panel"):
        table = surface.table(_two(), None, t, on, n=257)
        assert np.allclose(table[[0, -1], :3], style.srgb([p["danger"], p["safe"]]))
        under = style.srgb([p.surfaces[on]])[0]
        rgb = table[:, 3:] * table[:, :3] + (1 - table[:, 3:]) * under
        lab = style.lab_rgb(rgb)
        d = style.ciede2000(lab[:-1], lab[1:])
        assert all(h.std() / h.mean() < 0.01 for h in (d[:128], d[128:])), (name, mode, on)
        assert table[128, 3] == surface.ALPHA[0]
        reach = style.ciede2000(lab[[0, -1]], style.lab_rgb(under[None]))
        weak = int(np.argmin(reach))
        assert table[[0, -1][weak], 3] == pytest.approx(surface.ALPHA[1])
        apart = min(style.delta_e_rgb(rgb[:1], rgb[-1:], k)[0, 0] for k in ("protan", "deutan"))
        assert apart >= style.CVD_TARGET, (name, mode, on)
        assert (reach[1 - weak] == pytest.approx(reach[weak], rel=0.01)
                or apart == pytest.approx(style.CVD_TARGET, abs=0.1)), (name, mode, on)


def _tiled() -> layers.Surface:
    """Two rows of four cells 4 m across, on y = 25 and 29 clear of every marking: lowering it
    all, saying nothing, raising it all at a quarter of the area, and raising it with no size."""
    return layers.Surface(x=np.array([-30.0, -26.0, -22.0, -18.0]), y=np.array([25.0, 29.0]),
                          values=np.tile([0.0, 0.5, 1.0, 1.0], (2, 1)),
                          size=np.tile([1.0, 1.0, 0.25, np.nan], (2, 1)), diverging=True,
                          style="danger|safe", ends=("Lowers it", "Raises it"),
                          key={"Half": 0.5, "All": 1.0})


def test_a_field_with_a_size_is_tiles_of_that_area_in_its_values_colour(figure):
    """Read off the drawn squares and the rendered pixels: a cell with a size is a square on its
    centre, TILE_FILL of its side across at full size and its area its share of that, opaque in
    its value's colour laid over the tiles' base (`tile_colours`), the middle the base itself; a
    cell with no size draws nothing."""
    c = figure()
    t, field = c.theme, _tiled()
    (tiles,) = surface.draw(c.ax, field, CTX, theme=t)
    boxes = [path.vertices[:4] for path in tiles.get_paths()]
    assert len(boxes) == 6
    assert [np.ptp(b[:, 0]) for b in boxes[:3]] == pytest.approx(
        [4 * surface.TILE_FILL, 4 * surface.TILE_FILL, 2 * surface.TILE_FILL])
    assert np.array([b.mean(0) for b in boxes[:3]]) == pytest.approx(
        np.array([(-30.0, 25.0), (-26.0, 25.0), (-22.0, 25.0)]))
    got = _pixels(c, [(-30.0, 25.0), (-26.0, 25.0), (-22.0, 25.0), (-18.0, 25.0)])
    colours = surface.tile_colours(field, theme=t, n=257)
    assert np.abs(got[:3] - 255 * colours[[0, 128, 256]]).max() < TOL
    assert np.abs(got[1] - _over(surface.base(t), 1.0, t.palette.stage)).max() < TOL
    assert np.abs(got[3] - _over(t.palette.stage, 1.0, t.palette.stage)).max() < TOL


def test_a_tiled_fields_key_is_its_bar_and_a_square_per_size_sample_as_on_the_pitch(figure):
    """The bar between the field's own ends, then a square for each size sample, as many points
    across as the pitch draws a tile of that share, in the tiles' base; asked again without the
    pitch's axes, on the band's second row, it fails naming them."""
    from matplotlib.patches import Rectangle
    c = figure(legend=True, legend_rows=2)
    surface.key(c.legend, _tiled(), CTX, None, "Had he stood there", c.theme, ax=c.ax)
    ends = [c.theme.text("chip", e) for e in ("Lowers it", "Raises it")]
    assert [x.get_text() for x in c.legend.ax.texts] == ["Had he stood there", *ends, "Half",
                                                         "All"]
    squares = [p for p in c.legend.ax.patches if isinstance(p, Rectangle)]
    per_m = pitch.points_per_metre(c.ax)
    assert [s.get_width() for s in squares] == pytest.approx(
        [4 * surface.TILE_FILL * np.sqrt(share) * per_m for share in (0.5, 1.0)])
    assert all(s.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([surface.base(c.theme)])[0]))
               for s in squares)
    with pytest.raises(ValueError, match="axes"):
        surface.key(c.legend, _tiled(), CTX, None, "Again", c.theme)


def test_the_field_is_clipped_to_the_pitch_and_drawn_under_its_lines(figure):
    """Half a metre past the touchline the stage shows, and the halfway line reads over the field
    as the line it is."""
    c = figure()
    p = c.theme.palette
    full = layers.Surface(x=X, y=Y, values=np.ones((len(Y), len(X))), diverging=True,
                          teams=("away", "home"), style="kit")
    surface.draw(c.ax, full, CTX, KITS, c.theme)
    outside, line = _pixels(c, [(-40.0, 34.5), (0.0, READ_Y)])
    assert np.abs(outside - _over(p.stage, 1.0, p.stage)).max() < TOL
    field = _over(style.team_ends(KITS["away"].shirt, KITS["home"].shirt, p)[1],
                  surface.ALPHA[1], p.stage)
    chalk = _over(pitch.line_colour(p), 1.0, p.stage)
    assert np.linalg.norm(line - chalk) < np.linalg.norm(line - field)


def test_a_field_in_a_window_of_the_pitch_stops_at_the_windows_edge():
    """A window that cuts through the pitch: a metre inside its lower edge the field shows, and
    a metre below it, on the pitch still but past the axes, the stage does."""
    import matplotlib.pyplot as plt
    c = canvas.canvas(105, 68, "x", legend=False, theme=Theme(dpi=DPI), window=(-40, 0, -10, 20))
    c.fig.set_dpi(DPI)
    p = c.theme.palette
    full = layers.Surface(x=X, y=Y, values=np.ones((len(Y), len(X))), style="vision")
    surface.draw(c.ax, full, CTX, theme=c.theme)
    inside, below = _pixels(c, [(-20.0, -9.0), (-20.0, -11.0)])
    plt.close(c.fig)
    assert np.abs(inside - _over(p["vision"], surface.ALPHA[1], p.stage)).max() < TOL
    assert np.abs(below - _over(p.stage, 1.0, p.stage)).max() < TOL


def test_a_fields_shade_is_a_grey_under_it_keyed_in_its_words(figure):
    """Where the field says nothing and its shade everything, the pitch shows the neutral halfway
    to the stage at the top opacity, and where the shade is nothing, the stage; the shade is drawn
    under the field, and the legend keys it after the bar in the field's words for it. A shade
    without its words, or past a share, is refused."""
    c = figure(legend=True)
    t, p = c.theme, c.theme.palette
    shade = np.tile((X < 0) * 1.0, (len(Y), 1))
    field = layers.Surface(x=X, y=Y, values=np.zeros((len(Y), len(X))), style="vision",
                           shade=shade, shaded="Hidden")
    over, under = surface.draw(c.ax, field, CTX, theme=t)
    assert under.get_zorder() < over.get_zorder()
    grey, clear = _pixels(c, [(-40.0, READ_Y), (44.0, READ_Y)])
    neutral = t.muted().palette["neutral"]
    assert np.abs(grey - _over(neutral, surface.ALPHA[1], p.stage)).max() < TOL
    assert np.abs(clear - _over(p.stage, 1.0, p.stage)).max() < TOL
    surface.key(c.legend, field, CTX, None, "Vision", t)
    assert [x.get_text() for x in c.legend.ax.texts][-1] == "Hidden"
    with pytest.raises(ValueError, match="shaded"):
        layers.Surface(x=X, y=Y, values=shade, shade=shade)
    c = figure(legend=True)
    surface.key(c.legend, layers.Surface(x=X, y=Y, values=shade, style="vision", shade=shade,
                                         shade_style="cut"), CTX, None, "Vision", t)
    assert len(c.legend.ax.texts) == 3          # the heading and the bar's two ends, no patch
    with pytest.raises(ValueError, match="share"):
        layers.Surface(x=X, y=Y, values=shade, shade=2 * shade, shaded="Hidden")


def test_a_floor_starts_a_field_up_its_map_and_a_shade_is_cut_out_or_coloured(figure):
    """A field with a floor of 0.3 draws its lowest value in its map's row at 0.3 and a cell with
    no value as the stage. A shade of 1 cut out of it leaves the stage; in a role's colour, or
    one of one's own, it is that colour at the top opacity under the field."""
    from dataclasses import replace
    values = np.tile(np.where(X < 20, 0.0, np.nan), (len(Y), 1))
    shade = np.tile((X < -20) * 1.0, (len(Y), 1))
    field = layers.Surface(x=X, y=Y, values=values, style="vision", floor=0.3, shade=shade,
                           shade_style="cut")
    c = figure()
    t, p = c.theme, c.theme.palette
    assert len(surface.draw(c.ax, field, CTX, theme=t)) == 1
    cut, low, none = _pixels(c, [(-40.0, READ_Y), (2.5, READ_Y), (44.0, READ_Y)])
    row = _row(surface.table(field, theme=t), 0.3)
    lowest = _over(p["vision"], row[3], p.stage)
    assert row[3] > 0 and np.abs(low - lowest).max() < TOL
    assert max(np.abs(got - _over(p.stage, 1.0, p.stage)).max() for got in (cut, none)) < TOL
    for look, colour in (("danger", p["danger"]), ("#ff8800", "#ff8800")):
        c = figure()
        surface.draw(c.ax, replace(field, shade_style=look, shaded="Hidden"), CTX, theme=t)
        (got,) = _pixels(c, [(-40.0, READ_Y)])
        under = _over(colour, surface.ALPHA[1], p.stage) / 255
        want = 255 * (row[3] * style.srgb([p["vision"]])[0] + (1 - row[3]) * under)
        assert np.abs(got - want).max() < TOL
    with pytest.raises(ValueError, match="floor"):
        layers.Surface(x=X, y=Y, values=values, floor=1.0)


def test_the_cells_keep_their_place_in_either_order_of_their_centres(figure):
    """y given from the top down draws the top half where it is."""
    c = figure()
    top = np.where(Y[::-1] > 0, 1.0, 0.0)[:, None] * np.ones(len(X))
    field = layers.Surface(x=X, y=Y[::-1], values=top, diverging=True, teams=("away", "home"),
                           style="kit")
    surface.draw(c.ax, field, CTX, KITS, c.theme)
    high, low = _pixels(c, [(-40.0, 25.0), (-40.0, -25.0)])
    away, home = style.team_ends(KITS["away"].shirt, KITS["home"].shirt, c.theme.palette)
    assert np.abs(high - _over(home, surface.ALPHA[1], c.theme.palette.stage)).max() < TOL
    assert np.abs(low - _over(away, surface.ALPHA[1], c.theme.palette.stage)).max() < TOL
    with pytest.raises(ValueError, match="evenly spaced"):
        surface.draw(c.ax, layers.Surface(x=np.r_[0.0, 1.0, 3.0], y=Y[:2],
                                          values=np.zeros((2, 3))), CTX, KITS, c.theme)


def test_the_kit_style_needs_its_teams_and_the_kits():
    with pytest.raises(ValueError, match="kits"):
        surface.table(_banded(), None)
    with pytest.raises(ValueError, match="teams"):
        surface.table(_banded(teams=None), KITS)


def test_kits_that_cannot_carry_it_fall_back_to_crameris_map():
    """Two grey shirts leave no usable pair (`style.team_ends`), so the dark mode draws berlin:
    its two ends and, at 0.5, its middle, and every row between on berlin's curve, in order,
    within half of berlin's longest step of one of its colours."""
    grey = {side: Kit.from_colours("#808080", "#000000", "test") for side in ("home", "away")}
    rgb = surface.table(_banded(), grey, Theme(), n=257)[:, :3]
    assert np.allclose(rgb[[0, 128, -1]], style.crameri("berlin", 257)[[0, 128, -1]])
    berlin = style.crameri("berlin")
    gap = np.linalg.norm(rgb[:, None] - berlin[None], axis=2)
    step = np.linalg.norm(np.diff(berlin, axis=0), axis=1).max()
    assert gap.min(1).max() <= step / 2 and (np.diff(gap.argmin(1)) >= 0).all()


def test_a_muted_theme_draws_the_shirts_and_crameri_halfway_to_the_stage():
    """A secondary two-team field: each end the shirt `Palette.tone` moves halfway to the stage,
    and Crameri's map, where it stands in, its two ends moved the same way."""
    m = Theme().muted()
    p = m.palette
    away, home = style.team_ends(KITS["away"].shirt, KITS["home"].shirt, p)
    rgb = surface.table(_banded(), KITS, m)[:, :3]
    assert np.abs(255 * rgb[[0, -1]] - 255 * style.srgb([p.tone(away), p.tone(home)])).max() < 1
    grey = {side: Kit.from_colours("#808080", "#000000", "test") for side in ("home", "away")}
    rgb = surface.table(_banded(), grey, m)[:, :3]
    ends = style.crameri("berlin")[[0, -1]]
    want = style.srgb([p.tone(c) for c in style.to_hex(style.decode(ends))])
    assert np.abs(255 * (rgb[[0, -1]] - want)).max() < 1 and not np.allclose(rgb[[0, -1]], ends)


def test_a_field_that_is_not_a_share_is_at_full_strength_at_its_vmax(figure):
    """A field weighed by an xG, 0.04 at most: at full strength at its own vmax, at half of it
    where the caller asks for twice that, and invisible on the scale of a share."""
    c = figure()
    p = c.theme.palette
    field = layers.Surface(x=X, y=Y, values=np.full((len(Y), len(X)), 0.04),
                           style="dangerous_space", vmax=0.04)
    surface.draw(c.ax, field, CTX, theme=c.theme)
    (full,) = _pixels(c, [(AT[1.0], READ_Y)])
    assert np.abs(full - _over(p["danger"], surface.ALPHA[1], p.stage)).max() < TOL
    c = figure()
    surface.draw(c.ax, field, CTX, theme=c.theme, vmax=0.08)
    (half,) = _pixels(c, [(AT[1.0], READ_Y)])
    row = _row(surface.table(field, theme=c.theme), 0.5)
    assert np.allclose(row[:3], style.srgb([p["danger"]])[0]) and 0 < row[3] < surface.ALPHA[1]
    assert np.abs(half - _over(p["danger"], row[3], p.stage)).max() < TOL


def test_the_legend_bar_reads_as_the_pitch_does(figure):
    """On the turf the bar is laid over the turf's colour: its home end is the pitch's colour of a
    home cell on a light stripe. Read at twice the dpi a pixel and a half inside the bar's end,
    since the image ends on a whole pixel: there the map is at 0.997 of its length."""
    c = figure(legend=True, turf=True)
    c.fig.set_dpi(2 * DPI)
    field = _banded()
    surface.draw(c.ax, field, CTX, KITS, c.theme, surface="turf")
    surface.key(c.legend, field, CTX, KITS, "Control of the space", c.theme, surface="turf")
    bar = c.legend.ax.images[-1]
    x0, x1, y0, y1 = bar.get_extent()
    (end,) = _pixels(c, [(x1 - 1.5 * 72 / (2 * DPI), (y0 + y1) / 2)], ax=c.legend.ax)
    (cell,) = _pixels(c, [(AT[1.0], READ_Y)])
    assert np.abs(end - cell).max() < TOL


def test_a_layer_from_another_package_draws_as_the_surface_it_returns(tmp_path, monkeypatch,
                                                                      figure):
    """No line of trackviz knows the toy: a one-team field in a role's colour, from the stage at 0
    to the role at its top opacity at 1."""
    _install_plugin(tmp_path, "toyplugin_surface", "toy_surface", body="""
            def compute(self, ctx):
                import numpy as np
                x, y = np.arange(-52.5, 52.6, 1.0), np.arange(-34.0, 34.1, 1.0)
                return layers.Surface(x=x, y=y, values=np.tile((x < 0) * 1.0, (len(y), 1)),
                                      style="vision")
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    (out,) = layers.run(layers.get("toy_surface"), CTX)
    c = figure()
    surface.draw(c.ax, out, CTX, theme=c.theme)
    lit, dark = _pixels(c, [(-40.0, READ_Y), (44.0, READ_Y)])
    p = c.theme.palette
    assert np.abs(lit - _over(p["vision"], surface.ALPHA[1], p.stage)).max() < TOL
    assert np.abs(dark - _over(p.stage, 1.0, p.stage)).max() < TOL
