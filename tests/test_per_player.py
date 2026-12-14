"""viz/per_player.py: a value per player read off the rendered pixels and the drawn artists: a ring
on its token where the carrier's ring sits, round the carrier's own with a clear gap, cased and
dashed as its colour and provenance ask; a word as a tag centred over its player; the ring's key;
and a layer from another package drawn as it returns. The thresholds leave room, set by eye, over
what these renders measure: a centre 0.77 px off against 1.5 allowed, a radius 0.004 m off against
0.02, 0.093 m of clean stage between the two rings against 0.05 asked, a tag's pixels 0.64 px off
its player against 1.5."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from test_layers import _install_plugin  # noqa: E402
from trackviz import kitcolours, layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.viz import Theme, canvas, furniture, per_player, players  # noqa: E402
from trackviz.viz.pitch import points_per_metre  # noqa: E402

DPI = 150
ROSTER = pd.DataFrame({"player_id": [1, 2], "team": ["home", "away"], "jersey_number": [9, 4],
                       "position": ["CF", "CB"]})
SHEET = {"home_team_kit": {"jersey_color": "#60afff", "number_color": "#0000a0"},
         "away_team_kit": {"jersey_color": "#ffff00", "number_color": "#ff0000"}}
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              ROSTER, SHEET)
XY = {1: (12.3, 6.7), 2: (-20.0, -10.0)}
PLAYERS = pd.DataFrame({"frame_id": 0, "player_id": [1, 2], "team": ["home", "away"],
                        "x": [XY[1][0], XY[2][0]], "y": [XY[1][1], XY[2][1]]})
# player 1 is on the ball
CTX = layers.Context(MATCH, pd.Series({"frame_id": 0}), PLAYERS,
                     pd.DataFrame({"event_type": ["player_possession"], "player_id": [1],
                                   "frame_start": [0]}))


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []

    def make(mode="dark", legend=False):
        t = Theme(palette=style.palette("trackviz", mode), dpi=DPI)
        c = canvas.canvas(105, 68, "x", legend=legend, theme=t)
        c.fig.set_dpi(DPI)
        made.append(c)
        kits = kitcolours.match_kits(SHEET, style.avoid(t.palette))
        players.draw_players(c.ax, CTX, players.player_colours(CTX, kits), t)
        return c

    yield make
    for c in made:
        plt.close(c.fig)


def _image(c) -> np.ndarray:
    c.fig.canvas.draw()
    return np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(float)


def _px(c, img, xy) -> np.ndarray:
    """(2,) a point in metres as (column, row) of the rendered image."""
    p = c.ax.transData.transform([xy])[0]
    return np.array([p[0], img.shape[0] - p[1]])


def _ring(c, img, pid, colour) -> tuple[float, float]:
    """The ring round player `pid` read off the pixels of its colour: how far the middle of those
    pixels is from the token's centre, in pixels, and their median distance to it, in metres."""
    per_px = points_per_metre(c.ax) * DPI / 72
    ys, xs = np.nonzero(np.abs(img - 255 * style.srgb([colour])[0]).max(-1) < 40)
    centre = _px(c, img, XY[pid])
    d = np.hypot(xs - centre[0], ys - centre[1])
    near = d < 4 * per_px
    off = np.hypot(xs[near].mean() - centre[0], ys[near].mean() - centre[1])
    return off, float(np.median(d[near]) / per_px)


def test_a_ring_sits_on_its_token_where_the_carriers_ring_does(figure):
    c = figure()
    colour = c.theme.colour("offside_position")
    per_player.draw(c.ax, layers.PerPlayer(values=pd.Series({2: True}), style="offside_position"),
                    CTX, c.theme)
    off, r = _ring(c, _image(c), 2, colour)
    assert off < 1.5 and r == pytest.approx(players.TOKEN_M / 2 + players.RING_M, abs=0.02)


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_on_the_carrier_a_ring_goes_round_his_with_clean_stage_between(figure, mode):
    """Walking out from the carrier's centre: his ring's ink, then at least 0.05 m of the stage's
    own colour before the next ring's ink or colour, in four directions; on the light stage the
    next ring carries edges of the same ink as the carrier's ring."""
    c = figure(mode)
    t = c.theme
    out = layers.PerPlayer(values=pd.Series({1: True}), style="offside_position")
    per_player.draw(c.ax, out, CTX, t)
    img = _image(c)
    colour, ink, stage = (255 * style.srgb([v])[0] for v in
                          (t.colour("offside_position"), t.palette.ink, t.palette.stage))
    off, r = _ring(c, img, 1, t.colour("offside_position"))
    assert off < 1.5 and r == pytest.approx(per_player.radius(c.ax,True), abs=0.02)
    per_px, step = points_per_metre(c.ax) * DPI / 72, 0.25
    radii = np.arange(0, 3.2 * per_px, step)
    for direction in ((1, 0), (0, 1), (-1, 0), (0.7071, -0.7071)):
        pts = _px(c, img, XY[1]) + np.outer(radii, direction)
        col = img[pts[:, 1].astype(int), pts[:, 0].astype(int)]
        is_ink = np.abs(col - ink).max(-1) < 60
        start = np.flatnonzero((radii > (players.TOKEN_M / 2 + 0.1) * per_px) & is_ink)[0]
        end = start + np.flatnonzero(~is_ink[start:])[0]
        nxt = end + np.flatnonzero(is_ink[end:] | (np.abs(col[end:] - colour).max(-1) < 60))[0]
        clean = np.sum(np.abs(col[end:nxt] - stage).max(-1) < 12) * step / per_px
        assert clean >= 0.05, (direction, clean)


def test_a_ring_is_cased_where_its_colour_needs_it_and_dashed_when_not_real(figure):
    """The green of what a team can reach needs its ink on the light stage, and a muted theme's
    ring, a secondary layer's, goes without it."""
    light = figure("light")
    colour = light.theme.colour("space")
    assert style.casing(colour, light.theme.palette.stage)
    out = layers.PerPlayer(values=pd.Series({2: True}), style="space")
    cased = per_player.draw(light.ax, out, CTX, light.theme)
    assert [a.get_edgecolor()[:3] for a in cased] == [
        tuple(style.srgb([style.casing(colour, light.theme.palette.stage)])[0]),
        tuple(style.srgb([colour])[0])]
    (muted,) = per_player.draw(light.ax, out, CTX, light.theme.muted())
    assert muted.get_edgecolor()[:3] == pytest.approx(
        tuple(style.srgb([style.mix(colour, light.theme.palette.stage, style.MUTE)])[0]))
    dark = figure("dark")
    est = layers.PerPlayer(values=out.values, style="offside_position", provenance="estimated")
    arts = per_player.draw(dark.ax, est, CTX, dark.theme)
    assert len(arts) == 1 and arts[0].get_linestyle() != "-"


def _rings(arts, c) -> dict[int, tuple[float, float]]:
    """Each player's ring as drawn, its casing left out: (radius, width) in metres, by the player
    whose token it circles."""
    per_m = points_per_metre(c.ax)
    who = {xy: pid for pid, xy in XY.items()}
    return {who[tuple(np.round(a.center, 6))]: (a.get_radius(), a.get_linewidth() / per_m)
            for a in arts if a.get_zorder() == per_player.RING_Z}


def test_a_number_is_a_ring_as_wide_as_its_share_growing_outwards(figure):
    """The largest value is VALUE_W_M[1] wide and half of it the middle of the range; each ring
    keeps a boolean ring's inner edge, round the carrier's ring on the carrier, and the pixels put
    its middle where its artist does. Nothing at 0 or below; `vmax` sets the share, the output's
    own (`PerPlayer.vmax`) unless `draw` is given one."""
    c = figure()
    lo, hi = per_player.VALUE_W_M
    out = layers.PerPlayer(values=pd.Series({2: 4.0, 1: 2.0}), style="cover")
    rings = _rings(per_player.draw(c.ax, out, CTX, c.theme), c)
    assert rings[2][1] == pytest.approx(hi) and rings[1][1] == pytest.approx((lo + hi) / 2)
    for pid, (r, w) in rings.items():
        edge = per_player.radius(c.ax,pid == 1) - per_player.RING_W_M / 2
        assert r - w / 2 == pytest.approx(edge)
    # an annulus's pixels sit at a median distance of the root mean square of its two edges
    (mid, w), off, r = rings[2], *_ring(c, _image(c), 2, c.theme.colour("cover"))
    assert off < 1.5 and r == pytest.approx(np.hypot(mid - w / 2, mid + w / 2) / np.sqrt(2),
                                            abs=0.02)
    c = figure()
    out = layers.PerPlayer(values=pd.Series({2: 4.0, 1: -1.0}), style="cover")
    assert set(_rings(per_player.draw(c.ax, out, CTX, c.theme), c)) == {2}
    c = figure()
    out = layers.PerPlayer(values=pd.Series({2: 4.0}), style="cover")
    (w,) = (w for _, w in _rings(per_player.draw(c.ax, out, CTX, c.theme, vmax=8.0), c).values())
    assert w == pytest.approx((lo + hi) / 2)
    c = figure()
    own = layers.PerPlayer(values=pd.Series({2: 4.0}), style="cover", vmax=8.0)
    (w,) = (w for _, w in _rings(per_player.draw(c.ax, own, CTX, c.theme), c).values())
    assert w == pytest.approx((lo + hi) / 2)
    c = figure()
    (w,) = (w for _, w in _rings(per_player.draw(c.ax, own, CTX, c.theme, vmax=4.0), c).values())
    assert w == pytest.approx(hi)
    for top in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="vmax"):
            layers.PerPlayer(values=pd.Series({2: 4.0}), vmax=top)


COVER = layers.PerPlayer(values=pd.Series({2: 4.0, 1: 2.0}), style="cover",
                         cells=pd.DataFrame({"Dangerous m²": [4.0, 2.0], "Total m²": [9.5, 12.3]},
                                            index=[2, 1]),
                         table={"Dangerous m²": ".1f", "Total m²": ".1f"})
COLOURS = pd.DataFrame({"player_id": [1, 2], "shirt": ["#60afff", "#ffff00"],
                        "number": ["#0000a0", "#ff0000"]})


def _panel(c, **kw) -> list[list[str]]:
    """The panel's words row by row from the top, each row left to right: its heading and its
    columns' names as text, its cells as the legend recorded them (`Legend.cells`)."""
    per_player.panel(c.legend, COVER, c.ax, CTX, COLOURS, "Taken away", **kw)
    rows: dict[float, list] = {}
    for x in c.legend.ax.texts:
        rows.setdefault(round(x.get_position()[1], 1), []).append((x.get_position()[0],
                                                                   x.get_text()))
    for cell in c.legend.cells:
        rows.setdefault(round(cell.baseline, 1), []).append((cell.right, cell.text))
    return [[text for _, text in sorted(r)] for _, r in sorted(rows.items(), reverse=True)]


def _bold(c) -> list[str]:
    return [cell.text for cell in c.legend.cells if cell.bold]


def test_a_tables_figures_are_tabular_each_digit_as_wide_as_the_widest():
    """Inter's digits are proportional; a table's cells set each in the widest's advance, the
    tabular figures a column asks for (Muth 2022), so "1111" is as wide as "0000"."""
    kw = Theme().font("body")
    assert len({round(furniture.tracked(d, kw, 0.0)[1], 6) for d in "0123456789"}) > 1
    assert furniture.tabular("1111", kw)[1] == pytest.approx(furniture.tabular("0000", kw)[1])
    assert furniture.tabular("0.5", kw)[1] < furniture.tabular("0.50", kw)[1]


def test_the_panel_lists_a_players_cells_keyed_by_his_token_as_asked(figure):
    """A row per player, the largest drawn value first, beside his token in his shirt; the
    highest of each column in bold; and the columns, rows, order and bold asked for."""
    from matplotlib.patches import Circle
    c = figure(legend="side")
    assert _panel(c, keys=False) == [["Taken away"], ["Dangerous m²", "Total m²"],
                                     ["4.0", "9.5"], ["2.0", "12.3"]]
    discs = [p for p in c.legend.ax.patches if isinstance(p, Circle)]
    assert [tuple(d.get_facecolor()[:3]) for d in discs] == [
        tuple(style.srgb([s])[0]) for s in ("#ffff00", "#60afff")]
    assert _bold(c) == ["4.0", "12.3"]
    c = figure(legend="side")
    assert _panel(c, columns=["Total m²"], sort="Total m²", bold=False, keys=False)[1:] == [
        ["Total m²"], ["12.3"], ["9.5"]]
    assert _bold(c) == []
    c = figure(legend="side")
    assert _panel(c, rows={1}, bold={1}, keys=False)[2:] == [["2.0", "12.3"]]
    assert _bold(c) == ["2.0", "12.3"]
    with pytest.raises(KeyError, match="no Area"):
        _panel(figure(legend="side"), columns=["Area"])
    with pytest.raises(ValueError, match="lacks Area"):
        layers.PerPlayer(values=COVER.values, cells=COVER.cells, table={"Area": ".1f"})
    with pytest.raises(TypeError, match="format spec"):
        layers.PerPlayer(values=COVER.values, cells=COVER.cells.assign(Who="a"),
                         table={"Who": ".1f"})


def test_a_cell_is_bold_when_written_as_its_columns_highest(figure):
    """4.04 and 4.0 both read "4.0" at one decimal: both bold, where the value alone bolded one."""
    c = figure(legend="side")
    tied = layers.PerPlayer(values=pd.Series({2: 4.04, 1: 4.0}), style="cover",
                            cells=pd.DataFrame({"Dangerous m²": [4.04, 4.0]}, index=[2, 1]),
                            table={"Dangerous m²": ".1f"})
    per_player.panel(c.legend, tied, c.ax, CTX, COLOURS, "Taken away", keys=False)
    assert _bold(c) == ["4.0", "4.0"]


def test_a_table_that_does_not_fit_down_the_column_fails(figure):
    c = figure(legend="side")
    rows = [("#ffffff", "#000000", "1", ["1.0"], [False])] * 100
    with pytest.raises(ValueError, match="fewer rows"):
        c.legend.table(["A"], rows, 10.0)


def test_the_panel_keys_its_rings_over_the_table(figure):
    """Every mark that carries a value is labelled: over the table, the rings' key, the layer's
    samples (`PerPlayer.key`), else a quarter, a half and the whole of the largest value on the
    frame; keys=False leaves it out."""
    c = figure(legend="side")
    rows = _panel(c)
    assert rows[:4] == [["Taken away"], ["1"], ["2"], ["4"]]
    assert rows[4:] == [["Dangerous m²", "Total m²"], ["4.0", "9.5"], ["2.0", "12.3"]]
    c = figure(legend="side")
    named = layers.PerPlayer(values=COVER.values, cells=COVER.cells, table=COVER.table,
                             style="cover", key={"2 m²": 2.0, "4 m²": 4.0})
    per_player.panel(c.legend, named, c.ax, CTX, COLOURS, "Taken away")
    assert [t.get_text() for t in c.legend.ax.texts][:3] == ["Taken away", "2 m²", "4 m²"]
    with pytest.raises(TypeError, match="words to numbers"):
        layers.PerPlayer(values=COVER.values, key={"a": "b"})


def test_a_numbers_key_is_a_ring_per_sample_as_wide_as_on_the_pitch(figure):
    c = figure(legend=True)
    lo, hi = per_player.VALUE_W_M
    per_player.key(c.legend, COVER, "Space taken away", c.theme, c.ax, CTX,
                   {"2 m²": 2.0, "4 m²": 4.0})
    per_m = points_per_metre(c.ax)
    circles = [p for p in c.legend.ax.patches if hasattr(p, "get_radius")]
    assert [p.get_linewidth() for p in circles] == pytest.approx(
        [(lo + hi) / 2 * per_m, hi * per_m])
    assert [t.get_text() for t in c.legend.ax.texts] == ["Space taken away", "2 m²", "4 m²"]
    with pytest.raises(ValueError, match="pass both"):
        per_player.key(c.legend, COVER, "x", c.theme, samples={"a": 1.0})


@pytest.mark.parametrize("name", list(style.PRESETS))
@pytest.mark.parametrize("mode", ["dark", "light"])
def test_a_tags_words_read_at_wcag_text_contrast_on_every_meaning(name, mode):
    """A tag's text is black or white (`furniture.TAG_INKS`): on every meaning's colour, at full
    strength and muted, it holds WCAG 2.1's 4.5:1 for text (SC 1.4.3), where the greys 950 and 25
    leave the skillcorner preset's red at 4.47."""
    p = style.palette(name, mode)
    for colour in list(p.meanings.values()) + list(style.muted(p).meanings.values()):
        assert max(style.contrast(colour, i) for i in furniture.TAG_INKS) >= 4.5, colour


def test_a_word_is_a_tag_centred_over_its_player_in_the_ink_that_reads(figure):
    c = figure()
    out = layers.PerPlayer(values=pd.Series({2: "Offside position", 1: None}),
                           style="offside_position")
    box, words = per_player.draw(c.ax, out, CTX, c.theme)
    assert box.get_x() + box.get_width() / 2 == pytest.approx(XY[2][0], abs=1e-9)
    assert box.get_y() - XY[2][1] > per_player.radius(c.ax,True)
    colour = c.theme.colour("offside_position")
    assert words.get_facecolor()[:3] == pytest.approx(
        tuple(style.srgb([max(furniture.TAG_INKS, key=lambda i: style.contrast(colour, i))])[0]))
    assert style.contrast(colour, max(furniture.TAG_INKS, key=lambda i: style.contrast(colour, i))
                          ) >= 4.5
    img = _image(c)
    centre = _px(c, img, XY[2])
    ys, xs = np.nonzero(np.abs(img - 255 * style.srgb([colour])[0]).max(-1) < 40)
    above = ys < centre[1]
    assert abs((xs[above].min() + xs[above].max()) / 2 - centre[0]) < 1.5


def test_players_off_the_frame_are_left_out_and_the_kits_are_refused(figure):
    c = figure()
    out = layers.PerPlayer(values=pd.Series({99: True, 2: False}), style="offside_line")
    assert per_player.draw(c.ax, out, CTX, c.theme) == []
    with pytest.raises(ValueError, match="role"):
        per_player.draw(c.ax, layers.PerPlayer(values=pd.Series({2: True}), style="kit"), CTX,
                        c.theme)


def test_a_ring_s_key_is_a_ring_in_its_colour_and_a_word_needs_none(figure):
    c = figure(legend=True)
    ring = layers.PerPlayer(values=pd.Series({2: True}), style="offside_position")
    per_player.key(c.legend, ring, "Offside position", c.theme)
    per_player.key(c.legend, layers.PerPlayer(values=pd.Series({2: "x"}), style="offside_line"),
                   "Word", c.theme)
    texts = [t.get_text() for t in c.legend.ax.texts]
    circles = [p for p in c.legend.ax.patches if hasattr(p, "get_radius")]
    assert texts == ["Offside position"] and circles
    assert circles[-1].get_edgecolor()[:3] == pytest.approx(
        tuple(style.srgb([c.theme.colour("offside_position")])[0]))


def test_a_muted_layers_key_goes_without_the_casing_its_full_one_takes(figure):
    """On the light stage the green ring's key carries its ink; drawn for a muted layer it does
    not, as that layer's rings on the pitch do not."""
    ring = layers.PerPlayer(values=pd.Series({2: True}), style="space")
    counts = []
    for muted in (False, True):
        c = figure("light", legend=True)
        per_player.key(c.legend, ring, "Space", c.theme.muted() if muted else c.theme)
        counts.append(sum(hasattr(p, "get_radius") for p in c.legend.ax.patches))
    assert counts == [2, 1]


def test_a_layer_from_another_package_draws_as_the_values_it_returns(tmp_path, monkeypatch,
                                                                     figure):
    _install_plugin(tmp_path, "toyplugin_rings", "toy_rings", body="""
            def compute(self, ctx):
                import pandas as pd
                return layers.PerPlayer(values=pd.Series({2: True}), style="pressure")
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    (out,) = layers.run(layers.get("toy_rings"), CTX)
    c = figure()
    per_player.draw(c.ax, out, CTX, c.theme)
    off, r = _ring(c, _image(c), 2, c.theme.colour("pressure"))
    assert off < 1.5 and r == pytest.approx(players.TOKEN_M / 2 + players.RING_M, abs=0.02)
