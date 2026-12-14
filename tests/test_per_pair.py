"""viz/per_pair.py: a value per pair of players read off the drawn artists and the rendered pixels:
the lane's shape as the viewer builds it, its axis and width on the pitch, its opacity from the
strength, its edges, its casing where it does not hold 3:1, its word over the second player, what
is left out, the dashes of what is not real, its words in the panel beside the pitch or, asked, by
their players inside the pitch and off every player and each other, its keys, and a layer from
another package drawn as it returns. The pixel thresholds leave room, set by eye, over what these
renders measure: the band's middle 0.80 px off the lane's axis against 1.5 allowed, its width
0.051 m off against 0.1, a tag's pixels 0.28 px off its player against 1.5."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from test_layers import _install_plugin  # noqa: E402
from trackviz import layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.viz import Theme, canvas, per_pair  # noqa: E402
from trackviz.viz.pitch import points_per_metre  # noqa: E402

DPI = 150
ROSTER = pd.DataFrame({"player_id": [1, 2, 3], "team": ["home"] * 3, "jersey_number": [9, 4, 7],
                       "position": ["CF", "CB", "CM"]})
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              ROSTER, {})
XY = {1: (-20.0, 5.0), 2: (20.0, 5.0), 3: (5.0, -20.0)}
PLAYERS = pd.DataFrame({"frame_id": 0, "player_id": [1, 2, 3], "team": "home",
                        "x": [v[0] for v in XY.values()], "y": [v[1] for v in XY.values()]})
CTX = layers.Context(MATCH, pd.Series({"frame_id": 0}), PLAYERS)


def _pairs(**columns) -> layers.PerPair:
    base = {"from_id": [1], "to_id": [2], "value": [1.0]}
    return layers.PerPair(pairs=pd.DataFrame(base | columns), style="options")


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []

    def make(mode="dark", legend=False):
        t = Theme(palette=style.palette("trackviz", mode), dpi=DPI)
        c = canvas.canvas(105, 68, "x", legend=legend, theme=t)
        c.fig.set_dpi(DPI)
        made.append(c)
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


def test_a_lane_is_the_viewers_from_the_first_player_to_the_second():
    """Its start 0.6 m out at 0.3 of its width, its end on the second player at the full width,
    whichever way the pair points."""
    a, b = np.array(XY[1]), np.array(XY[3])
    xy = per_pair.outline(a, b, 1.0)
    u = (b - a) / np.hypot(*(b - a))
    n = np.array([-u[1], u[0]])
    start = a + u * per_pair.START_M
    assert xy == pytest.approx(np.array([start + 0.15 * n, b + 0.5 * n, b - 0.5 * n,
                                         start - 0.15 * n]))
    assert per_pair.width(0.0) == pytest.approx(0.06) and per_pair.width(2.0) == pytest.approx(1.0)


def test_a_pair_closer_than_twice_the_start_keeps_a_lane_and_its_casing_by_it():
    """A presser 0.55 m from the attacker, as 26766 and 17231 stand on 28183 of 1996435: the lane
    starts half way, short of the second player, so its outline keeps an area and its casing's
    mitred corners stay within a metre of the pair."""
    from trackviz.viz import furniture
    a, b = np.array([0.0, 0.0]), np.array([0.55, 0.0])
    xy = per_pair.outline(a, b, float(per_pair.width(0.85)))
    area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1],
                                                                     np.roll(xy[:, 0], -1)))
    assert area > 0.05 and xy[0] == pytest.approx([0.275, 0.3 * per_pair.width(0.85) / 2])
    ring = furniture.band(xy, per_pair.CASE_M)
    assert np.hypot(*(ring.vertices - b).T).max() < 1.0


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_a_lane_drawn_sits_on_its_axis_and_widens_as_its_outline(figure, mode):
    c = figure(mode)
    t = c.theme
    per_pair.draw(c.ax, _pairs(strength=[1.0]), CTX, t)
    img = _image(c)
    blend = 255 * (0.72 * style.srgb([t.colour("options")])[0]
                   + 0.28 * style.srgb([t.palette.stage])[0])
    per_px = points_per_metre(c.ax) * DPI / 72
    start = XY[1][0] + per_pair.START_M
    for x in (-10.0, 0.0, 10.0):
        middle = _px(c, img, (x, XY[1][1]))
        rows = np.flatnonzero(np.abs(img[:, int(round(middle[0]))] - blend).max(-1) < 40)
        rows = rows[np.abs(rows - middle[1]) < 2 * per_px]
        frac = (x - start) / (XY[2][0] - start)
        expected = 2 * (0.15 + 0.35 * frac)
        assert abs(rows.mean() - middle[1]) < 1.5
        assert len(rows) / per_px == pytest.approx(expected, abs=0.1)


def test_opacity_follows_the_strength_between_the_viewers_floor_and_top(figure):
    c = figure()
    one = _pairs(strength=[1.0])
    many = layers.PerPair(pairs=pd.DataFrame({"from_id": [1, 1, 1], "to_id": [2, 3, 2],
                                              "value": [0.5, 0.5, 0.5],
                                              "strength": [0.0, np.nan, 0.5]}), style="options")
    assert per_pair.draw(c.ax, one, CTX, c.theme)[0].get_alpha() == pytest.approx(0.72)
    alphas = [a.get_alpha() for a in per_pair.draw(c.ax, many, CTX, c.theme)]
    assert alphas == pytest.approx([0.22, 0.22, 0.47])
    plain = per_pair.draw(c.ax, _pairs(), CTX, c.theme)
    assert plain[0].get_alpha() == pytest.approx(0.72)


def test_an_edge_takes_one_role_or_one_each_side_meeting_at_the_end(figure):
    c = figure()
    t = c.theme
    _, one = per_pair.draw(c.ax, _pairs(edge=["accent"]), CTX, t)
    assert one.get_color() == t.colour("accent") and len(one.get_xydata()) == 4
    _, left, right = per_pair.draw(c.ax, _pairs(edge=["accent|pressure"]), CTX, t)
    assert (left.get_color(), right.get_color()) == (t.colour("accent"), t.colour("pressure"))
    end = np.array(XY[2])
    assert left.get_xydata()[-1] == pytest.approx(end) == right.get_xydata()[-1]
    assert left.get_xydata()[0][1] > XY[1][1] > right.get_xydata()[0][1]


def test_words_bunched_by_the_touchline_keep_inside_and_off_every_player_and_each_other(figure):
    """Three options to players bunched by the top touchline, their words wider than the gaps
    between them: each tag stays inside the pitch's box, off every token and off the others; the
    edged option's word, set first, leaves the spot over its player, which would cross the box."""
    from matplotlib.patches import FancyBboxPatch

    from trackviz.viz.players import TOKEN_M
    xy = np.array([(-20.0, 0.0), (10.0, 33.0), (14.0, 31.5), (8.0, 29.0)])
    players = pd.DataFrame({"frame_id": 0, "player_id": [1, 2, 3, 4], "team": "home",
                            "x": xy[:, 0], "y": xy[:, 1]})
    ctx = layers.Context(MATCH, pd.Series({"frame_id": 0}), players)
    words = ["xT 0.080 · xPass 40% · xC 52%", "xT 0.010 · xPass 95% · xC 98%",
             "xT 0.002 · xPass 80% · xC 90%"]
    pairs = layers.PerPair(pairs=pd.DataFrame({"from_id": 1, "to_id": [3, 2, 4],
                                               "value": [0.1, 0.9, 0.3],
                                               "edge": ["", "pressure", ""], "label": words}),
                           style="options")
    c = figure()
    boxes = [a for a in per_pair.draw(c.ax, pairs, ctx, c.theme, tags=True)
             if isinstance(a, FancyBboxPatch)]
    assert len(boxes) == 3
    (x0, x1), (y0, y1) = sorted(c.ax.get_xlim()), sorted(c.ax.get_ylim())
    rects = [(b.get_x(), b.get_y(), b.get_x() + b.get_width(), b.get_y() + b.get_height())
             for b in boxes]
    for left, bottom, right, top in rects:
        assert x0 <= left and right <= x1 and y0 <= bottom and top <= y1
        gap = np.maximum(np.maximum(left - xy[:, 0], xy[:, 0] - right), 0) ** 2 + np.maximum(
            np.maximum(bottom - xy[:, 1], xy[:, 1] - top), 0) ** 2
        assert (np.sqrt(gap) > TOKEN_M / 2).all()
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    first = rects[0]
    assert first[1] < xy[1, 1]


def test_a_word_with_every_near_spot_taken_goes_further_out_tied_by_a_leader(figure):
    """Eight players in a ring 4.5 m round the one it names: the tag leaves the near spots, sits
    off every token, and a leader runs to it from the edge of its player's disc."""
    from matplotlib.patches import FancyBboxPatch, Polygon

    from trackviz.viz import furniture
    from trackviz.viz.players import NUMBER_SHARE, RING_M, TOKEN_M
    c = figure()
    turn = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    discs = np.vstack([[0.0, 0.0], 4.5 * np.c_[np.cos(turn), np.sin(turn)]])
    reach = TOKEN_M / 2 + RING_M
    leader, box, _ = furniture.tags(c.ax, np.zeros((1, 2)), ["xT 0.198 · xPass 51% · xC 80%"],
                                    "#e19000", c.theme, NUMBER_SHARE * TOKEN_M, 2.9, discs,
                                    reach)
    assert isinstance(leader, Polygon) and isinstance(box, FancyBboxPatch)
    left, bottom = box.get_x(), box.get_y()
    right, top = left + box.get_width(), bottom + box.get_height()
    gap = np.hypot(np.maximum(np.maximum(left - discs[:, 0], discs[:, 0] - right), 0),
                   np.maximum(np.maximum(bottom - discs[:, 1], discs[:, 1] - top), 0))
    assert (gap >= reach).all()
    assert np.hypot(*leader.get_xy()[[0, 3]].mean(0)) == pytest.approx(reach)


TABLE = pd.DataFrame({"from_id": 1, "to_id": [2, 3], "value": [0.2, 0.9], "xT": [0.02, 0.15],
                      "xPass": [0.9, 0.4], "Run": ["", "Behind"]})


def _table(**columns) -> layers.PerPair:
    return layers.PerPair(pairs=TABLE.assign(**columns), style="options",
                          table={"xT": ".3f", "xPass": ".0%", "Run": ""})


def _panel(c, **kw) -> list[list[str]]:
    """The panel's words row by row from the top, each row left to right: its heading and its
    columns' names as text, its cells as the legend recorded them (`Legend.cells`)."""
    colours = pd.DataFrame({"player_id": [1, 2, 3], "shirt": "#60afff", "number": "#121212"})
    per_pair.panel(c.legend, _table(), c.ax, CTX, colours, "By receiver", **kw)
    rows: dict[float, list] = {}
    for x in c.legend.ax.texts:
        rows.setdefault(round(x.get_position()[1], 1), []).append((x.get_position()[0],
                                                                   x.get_text()))
    for cell in c.legend.cells:
        rows.setdefault(round(cell.baseline, 1), []).append((cell.right, cell.text))
    return [[text for _, text in sorted(r)] for _, r in sorted(rows.items(), reverse=True)]


def _bold(c) -> list[str]:
    """The panel's cells set in bold."""
    return [cell.text for cell in c.legend.cells if cell.bold]


def test_the_panel_lists_the_table_a_row_per_pair_keyed_by_the_receivers_token(figure):
    """Off the pitch by default: the lanes alone on it, and in the panel the heading, the
    columns' names, then a row per pair, the widest lane first, its cells formatted beside the
    receiver's token in his shirt, as wide as the pitch draws it, with his number on it; the
    highest of each numeric column in bold."""
    from matplotlib.patches import Circle, PathPatch

    from trackviz.viz.players import TOKEN_M
    c = figure(legend="side")
    assert len(per_pair.draw(c.ax, _table(), CTX, c.theme)) == 2
    assert _panel(c) == [["By receiver"], ["xT", "xPass", "Run"], ["0.150", "40%", "Behind"],
                         ["0.020", "90%"]]
    discs = [p for p in c.legend.ax.patches if isinstance(p, Circle)]
    assert len(discs) == 2 and all(np.allclose(d.get_facecolor()[:3], style.srgb(["#60afff"])[0])
                                   for d in discs)
    assert 2 * discs[0].get_radius() == pytest.approx(TOKEN_M * points_per_metre(c.ax))
    paths = sum(isinstance(p, PathPatch) for p in c.legend.ax.patches)
    assert paths == 2 + len(c.legend.cells)          # each token's number, and each cell
    assert _bold(c) == ["0.150", "90%"]


def test_a_column_reads_centred_under_its_header_with_its_cells_set_right_on_one_edge(figure):
    """Each column's cells end on one edge, and the block they make, as wide as its widest cell in
    bold, sits centred under its header's ink."""
    from trackviz.viz import furniture
    c = figure(legend="side")
    _panel(c)
    t = c.theme
    head, bold = t.font("caption"), t.font("body") | {"weight": furniture.TABLE_BOLD}
    edges: dict[float, list] = {}
    for cell in c.legend.cells:
        edges.setdefault(round(cell.right, 6), []).append(cell)
    assert len(edges) == 3
    for name, edge in zip(("xT", "xPass", "Run"), sorted(edges)):
        (text,) = [x for x in c.legend.ax.texts if x.get_text() == t.text("caption", name)]
        x0, _, x1, _ = furniture.ink(text.get_text(), head)
        middle = text.get_position()[0] + (x0 + x1) / 2
        widest = max(np.ptp(furniture.tabular(cell.text, bold)[0].get_extents().get_points()[:, 0])
                     for cell in edges[edge])
        assert edge - widest / 2 == pytest.approx(middle, abs=1e-6)


def test_the_panel_keys_the_lanes_widths_and_edges_over_the_table(figure):
    """Every mark that carries a value is labelled: over the table, the layer's width samples
    (`PerPair.key`) and each edged lane's label beside its edge, under the one heading; keys=False
    leaves them out."""
    colours = pd.DataFrame({"player_id": [1, 2, 3], "shirt": "#60afff", "number": "#121212"})
    pairs = layers.PerPair(pairs=TABLE.assign(edge=["accent", ""], label=["Safest", ""]),
                           style="options", table={"xT": ".3f"},
                           key={"xT 0.05": 0.5, "xT 0.10": 1.0})
    c = figure(legend="side")
    per_pair.panel(c.legend, pairs, c.ax, CTX, colours, "By receiver")
    texts = [t.get_text() for t in c.legend.ax.texts]
    assert texts[:4] == ["By receiver", "xT 0.05", "xT 0.10", "Safest"]
    assert texts.count("By receiver") == 1
    c = figure(legend="side")
    per_pair.panel(c.legend, pairs, c.ax, CTX, colours, "By receiver", keys=False)
    assert [t.get_text() for t in c.legend.ax.texts] == ["By receiver", "xT"]


def test_the_panel_lists_the_columns_rows_order_and_bold_it_is_asked_for(figure):
    c = figure(legend="side")
    assert _panel(c, columns=["xPass", "xT"], sort="xPass", bold=False)[1:] == [
        ["xPass", "xT"], ["90%", "0.020"], ["40%", "0.150"]]
    assert _bold(c) == []
    c = figure(legend="side")
    assert _panel(c, rows={2}, bold={2})[2:] == [["0.020", "90%"]]
    assert _bold(c) == ["0.020", "90%"]
    assert _panel(figure(legend="side"), sort="xT", ascending=True)[2][0] == "0.020"
    with pytest.raises(KeyError, match="no xG"):
        _panel(figure(legend="side"), columns=["xG"])
    with pytest.raises(KeyError, match="sort"):
        _panel(figure(legend="side"), sort="xG")
    with pytest.raises(ValueError, match="column"):
        _panel(figure(legend="bottom"))


def test_a_pairs_words_are_its_label_or_its_tables_columns_and_tag_it_when_asked(figure):
    assert list(per_pair.words(_table())) == ["xT 0.020 · xPass 90%",
                                              "xT 0.150 · xPass 40% · Behind"]
    assert list(per_pair.words(_table(), columns=["xPass"])) == ["xPass 90%", "xPass 40%"]
    assert list(per_pair.words(_table(label=["mine", ""]))) == ["mine",
                                                                "xT 0.150 · xPass 40% · Behind"]
    from matplotlib.patches import FancyBboxPatch
    c = figure()
    arts = per_pair.draw(c.ax, _table(), CTX, c.theme, tags={3})
    assert sum(isinstance(a, FancyBboxPatch) for a in arts) == 1


def test_an_edged_lane_is_named_when_asked_in_its_edges_colour(figure):
    """An edge's colour alone does not tell a colour-blind reader which it is (WCAG 2.1, SC
    1.4.1): with tags="edged" each edged lane's word goes by its receiver in its edge's colour
    and a lane with no edge gets none; by default the pitch keeps the lanes alone."""
    from matplotlib.patches import FancyBboxPatch
    c = figure()
    pairs = layers.PerPair(pairs=pd.DataFrame({"from_id": [1, 1], "to_id": [2, 3],
                                               "value": [1.0, 0.5], "edge": ["pressure", ""],
                                               "label": ["Most dangerous", ""]}), style="options")
    boxes = [a for a in per_pair.draw(c.ax, pairs, CTX, c.theme, tags="edged")
             if isinstance(a, FancyBboxPatch)]
    assert len(boxes) == 1 and boxes[0].get_facecolor()[:3] == pytest.approx(
        tuple(style.srgb([c.theme.colour("pressure")])[0]))
    assert not any(isinstance(a, FancyBboxPatch)
                   for a in per_pair.draw(c.ax, pairs, CTX, c.theme))


def test_a_table_names_columns_the_pairs_carry_and_formats_only_numbers():
    with pytest.raises(ValueError, match="lacks xG"):
        layers.PerPair(pairs=TABLE, table={"xG": ".2f"})
    with pytest.raises(TypeError, match="format spec"):
        layers.PerPair(pairs=TABLE, table={"Run": ".2f"})


def test_a_label_is_a_tag_centred_over_the_second_player_where_that_is_free(figure):
    c = figure()
    lane, box, words = per_pair.draw(c.ax, _pairs(label=["xT 0.10 · xPass 80%"]), CTX, c.theme,
                                     tags=True)
    assert box.get_x() + box.get_width() / 2 == pytest.approx(XY[2][0], abs=1e-9)
    assert box.get_y() > XY[2][1]
    img = _image(c)
    centre = _px(c, img, XY[2])
    per_px = points_per_metre(c.ax) * DPI / 72
    ys, xs = np.nonzero(np.abs(img - 255 * style.srgb([c.theme.colour("options")])[0])
                        .max(-1) < 40)
    above = ys < centre[1] - per_px
    assert abs((xs[above].min() + xs[above].max()) / 2 - centre[0]) < 1.5


def test_pairs_off_the_frame_or_without_a_value_are_left_out(figure):
    c = figure()
    off = layers.PerPair(pairs=pd.DataFrame({"from_id": [1, 99], "to_id": [99, 2],
                                             "value": [0.5, 0.5]}), style="options")
    assert per_pair.draw(c.ax, off, CTX, c.theme) == []
    assert per_pair.draw(c.ax, _pairs(value=[np.nan]), CTX, c.theme) == []


def test_a_lane_not_real_is_outlined_and_edged_in_dashes(figure):
    c = figure()
    moved = layers.PerPair(pairs=_pairs(edge=["accent"]).pairs, style="options",
                           provenance="moved")
    lane, outline, edge = per_pair.draw(c.ax, moved, CTX, c.theme)
    assert outline.get_linestyle() != "-" and edge.get_linestyle() != "-"
    real = per_pair.draw(c.ax, _pairs(edge=["accent"]), CTX, c.theme)
    assert len(real) == 2 and real[1].get_linestyle() == "-"


def test_a_lanes_edges_and_dashes_stop_at_the_axes_box_as_the_lane_does(figure):
    """A line clipped to its lane alone would run past a window of the pitch, over the header:
    the edge and the dashed outline keep the axes' box beside the lane's path."""
    c = figure()
    moved = layers.PerPair(pairs=_pairs(edge=["accent"]).pairs, style="options",
                           provenance="moved")
    _, outline, edge = per_pair.draw(c.ax, moved, CTX, c.theme)
    for art in (outline, edge):
        assert art.get_clip_box() is c.ax.bbox and art.get_clip_path() is not None


def test_the_keys_draw_each_lane_as_wide_as_the_pitch_does(figure):
    c = figure(legend=True)
    per_pair.key(c.legend, _pairs(), c.ax, "Passing options", {"weak": 0.0, "strong": 1.0},
                 {"Safest": "accent"}, c.theme)
    per_m = points_per_metre(c.ax)
    heights = [np.ptp(p.get_xy()[:, 1]) for p in c.legend.ax.patches]
    assert heights == pytest.approx([0.06 * per_m, 1.0 * per_m, 1.0 * per_m])
    texts = [t.get_text() for t in c.legend.ax.texts]
    assert texts == ["Passing options", "weak", "strong", "Safest"]
    assert c.legend.ax.lines[-1].get_color() == c.theme.colour("accent")


def test_a_lane_under_3_to_1_where_it_sits_is_cased_round_its_outside_at_its_own_opacity(figure):
    """Pressure's red at the lanes' top falls under 3:1 on the light stage, the options' blue on
    the turf but not on the dark stage: a band CASE_M wide round the lane's outside, its hole the
    lane, in the ink that reads, at the lane's opacity, and the key cased the same; a muted theme
    cases nothing. A band's sides stand CASE_M out from the polygon's, either way round."""
    from matplotlib.patches import PathPatch

    from trackviz.viz import furniture
    from trackviz.viz.per_player import CASE_M
    square = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    for xy in (square, square[::-1]):
        outer = furniture.band(xy, 0.5).vertices[:4]
        assert sorted(map(tuple, outer)) == [(-0.5, -0.5), (-0.5, 1.5), (1.5, -0.5), (1.5, 1.5)]
    assert furniture.band(np.array([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]), 0.5) is None
    c = figure("light", legend=True)
    t = c.theme

    def pressure(strength):
        return layers.PerPair(pairs=pd.DataFrame({"from_id": [1], "to_id": [2], "value": [1.0],
                                                  "strength": [strength]}), style="pressure")

    lane, ring = per_pair.draw(c.ax, pressure(1.0), CTX, t)
    ink = t.case(style.over(t.colour("pressure"), 0.72, t.palette.stage), t.palette.stage)
    assert isinstance(ring, PathPatch) and ink and ring.get_alpha() == pytest.approx(0.72)
    assert ring.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([ink])[0]))
    hole = ring.get_path().vertices[5:9]
    assert hole == pytest.approx(lane.get_xy()[:4][::-1])
    assert per_pair.draw(c.ax, pressure(0.0), CTX, t)[1].get_alpha() == pytest.approx(0.22)
    dark = figure()
    assert len(per_pair.draw(dark.ax, _pairs(strength=[1.0]), CTX, dark.theme)) == 1
    assert len(per_pair.draw(dark.ax, _pairs(strength=[1.0]), CTX, dark.theme,
                             surface="turf")) == 2
    assert len(per_pair.draw(c.ax, pressure(1.0), CTX, t.muted())) == 1
    per_pair.key(c.legend, pressure(1.0), c.ax, "Pressure", {"strong": 1.0}, None, t)
    keyed = [p for p in c.legend.ax.patches if isinstance(p, PathPatch)
             and p.get_facecolor()[:3] == pytest.approx(tuple(style.srgb([ink])[0]))]
    assert len(keyed) == 1
    width = CASE_M * points_per_metre(c.ax)
    v = keyed[0].get_path().vertices
    assert np.ptp(v[:4, 0]) == pytest.approx(np.ptp(v[5:9, 0]) + 2 * width)


def test_a_pair_s_value_and_strength_are_numbers():
    with pytest.raises(TypeError, match="numbers"):
        layers.PerPair(pairs=pd.DataFrame({"from_id": [1], "to_id": [2], "value": ["wide"]}))
    with pytest.raises(TypeError, match="numbers"):
        _pairs(strength=["solid"])


def test_a_layer_from_another_package_draws_as_the_lanes_it_returns(tmp_path, monkeypatch,
                                                                    figure):
    _install_plugin(tmp_path, "toyplugin_lanes", "toy_lanes", body="""
            def compute(self, ctx):
                import pandas as pd
                return layers.PerPair(pairs=pd.DataFrame({"from_id": [1], "to_id": [3],
                                                          "value": [0.5]}), style="pressure")
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    (out,) = layers.run(layers.get("toy_lanes"), CTX)
    c = figure()
    lane = per_pair.draw(c.ax, out, CTX, c.theme)[0]
    assert lane.get_xy()[1] == pytest.approx(per_pair.outline(np.array(XY[1]), np.array(XY[3]),
                                                              0.53)[1])
