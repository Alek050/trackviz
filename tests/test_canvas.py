"""viz/pitch.py, viz/furniture.py and viz/canvas.py: the pitch at its size and real line width, the
layout in inches at a fixed size, the header, the legend's keys, the footer's credit and the
sheet's chips; and `canvas.figure`, its legend and its size by what it draws."""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from conftest import requires_data  # noqa: E402
from trackviz import style  # noqa: E402
from trackviz.viz import Theme, canvas, furniture, pitch, turn  # noqa: E402

# the longest standard title a layer gives, in ink, and a long title of one's own
LONGEST = "What the player nearest the ball can see"
OWN = "Attackers in an offside position and the line that sets it at the pass"
CHIPS = ("A-League 2024/25", "Round 17", "1 Feb 2025")
BUG = {"teams": ("Sydney FC", "Adelaide United"), "score": (1, 0), "clock": "2H 45:15",
       "kits": ("#60afff", "#ffff00")}
# the narrowest cases a layout meets: the band, the column, none, an upright half with either, a
# box taller than wide and two rows of band
NARROW = ({"legend": "bottom"}, {"legend": "side"}, {"legend": False}, {"window": "right"},
          {"window": "right", "legend": "side"}, {"window": (30, 50, -30, 30)},
          {"legend": "bottom", "legend_rows": 2})


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []
    yield made
    for c in made:
        plt.close(c.fig)


def _canvas(made, *args, **kwargs):
    c = canvas.canvas(*args, **kwargs)
    made.append(c)
    return c


def test_with_no_caption_the_layers_credit_their_models_in_plain_words(figure):
    """The caption names the model a figure draws (Kennedy et al. 2016; Brewer et al. 2025):
    every layer of the package gives a plain credit, never an author and a year, and with no
    caption the canvas joins those of the layers it is given; a caption written wins."""
    import re

    from trackviz import layers
    for name in layers.available():
        credit = layers.get(name).credit()
        assert credit and " by " in credit and not re.search(r"\b(19|20)\d\d\b", credit), name
    drawn = (layers.get("pitch_control"), layers.get("dominant_regions"))
    c = _canvas(figure, 105, 68, "x", layers=drawn)
    words = " ".join(x.get_text() for x in c.fig.texts)
    assert "Pitch control by databallpy" in words and "Voronoi regions by mplsoccer" in words
    c = _canvas(figure, 105, 68, "x", caption="Mine", layers=drawn)
    assert "databallpy" not in " ".join(x.get_text() for x in c.fig.texts)


def test_the_pitch_lines_are_the_faintest_grey_that_reads_on_the_stage():
    for mode in ("dark", "light"):
        p = style.palette(mode=mode)
        line = pitch.line_colour(p)
        assert style.contrast(line, p.stage) >= 3
        fainter = [g for g in style.GREYS.values()
                   if style.contrast(g, p.stage) < style.contrast(line, p.stage)]
        assert all(style.contrast(g, p.stage) < 3 for g in fainter)


def test_the_pitch_fills_its_box_at_its_true_aspect_and_its_lines_are_twelve_centimetres(figure):
    """At every pitch size of the data the pitch axes keep the pitch's aspect with PAD_M either
    side, the figure is one of SIZES, and a line is LINE_M of pitch wide in points."""
    for length, width in ((104, 68), (105, 68), (106, 68)):
        c = _canvas(figure, length, width, "A title")
        box = c.ax.get_position()
        fw, fh = c.fig.get_size_inches()
        aspect = (box.width * fw) / (box.height * fh)
        assert aspect == pytest.approx((length + 2 * pitch.PAD_M) / (width + 2 * pitch.PAD_M),
                                       rel=1e-6)
        assert (fw, fh) in canvas.SIZES.values()
        x0, x1 = c.ax.get_xlim()
        assert (x0, x1) == pytest.approx((-length / 2 - pitch.PAD_M, length / 2 + pitch.PAD_M))
        assert c.pitch.linewidth == pytest.approx(pitch.LINE_M * pitch.points_per_metre(c.ax))


def test_the_lines_take_the_palette_s_colour_and_the_theme_s_opacity_at_their_real_width(figure):
    t = Theme.preset(lines="#ffffff").but(lines_alpha=0.5)
    c = _canvas(figure, 105, 68, "A title", theme=t)
    assert (c.pitch.line_color, c.pitch.line_alpha, c.pitch.goal_alpha) == ("#ffffff", 0.5, 0.5)
    assert c.pitch.linewidth == pytest.approx(pitch.LINE_M * pitch.points_per_metre(c.ax))
    assert pitch.line_colour(t.palette, turf=True) == "#ffffff"
    assert pitch.line_colour(style.palette(), turf=True) == pitch.CHALK


def _inches(c):
    """The pitch axes' box in inches, (left, bottom, width, height)."""
    b, (fw, fh) = c.ax.get_position(), c.fig.get_size_inches()
    return b.x0 * fw, b.y0 * fh, b.width * fw, b.height * fh


def test_a_window_lies_in_the_whole_pitch_s_box_and_a_half_stands_upright(figure):
    """A box of one's own lies as tracked in the box the whole pitch takes, as large as its aspect
    lets it and centred there, so its edges, header and footer are the whole pitch's; a half
    keeps PAD_M round its lines, the halfway line's included, and stands upright with its goal on
    top, turn 1 for the right and -1 for the left, unless vertical=False lays it in that box too.
    The axes show exactly what is drawn, at its aspect, and a line is still LINE_M wide."""
    pad = pitch.PAD_M
    title = OWN
    chips = ("A-League 2024/25", "Round 17")
    whole = _canvas(figure, 105, 68, title, chips=chips)
    X, Y, W, H = _inches(whole)
    lying = ((_canvas(figure, 105, 68, title, chips=chips, window=(10, 55.5, -20, 20)),
              (10, 55.5, -20, 20)),
             (_canvas(figure, 105, 68, title, chips=chips, window="right", vertical=False),
              (-pad, 52.5 + pad, -34 - pad, 34 + pad)))
    upright = (34 + pad) * np.array([-1, 1, 0, 0]) + (0, 0, -pad, 52.5 + pad)
    standing = ((_canvas(figure, 105, 68, LONGEST, chips=chips, window="right"), 1, upright),
                (_canvas(figure, 105, 68, LONGEST, chips=chips, window="left"), -1, upright))
    for c, sense, shown in [(c, 0, shown) for c, shown in lying] + list(standing):
        assert c.turn == sense
        assert c.ax.get_xlim() + c.ax.get_ylim() == pytest.approx(tuple(shown))
        x, y, w, h = _inches(c)
        assert w / h == pytest.approx((shown[1] - shown[0]) / (shown[3] - shown[2]), rel=1e-6)
        assert c.pitch.linewidth == pytest.approx(pitch.LINE_M * pitch.points_per_metre(c.ax))
    for c, _ in lying:
        x, y, w, h = _inches(c)
        assert min(abs(w - W), abs(h - H)) < 1e-9 and w <= W + 1e-9 and h <= H + 1e-9
        assert (x + w / 2, y + h / 2) == pytest.approx((X + W / 2, Y + H / 2))
        assert c.edges == pytest.approx(whole.edges)
        assert [x.get_text() for x in c.fig.texts] == [x.get_text() for x in whole.fig.texts]
    assert pitch.rooms(105, 68, pitch.view(105, 68)) == (pad,) * 4
    assert pitch.rooms(105, 68, (10, 55.5, -20, 20)) == (0, 0, pad, 0)
    for wrong in ("top", (10, 5, -20, 20), (0, 1, 2)):
        with pytest.raises(ValueError, match="window"):
            pitch.view(105, 68, wrong)


def test_a_canvas_comes_out_at_a_standard_size_in_its_narrowest_cases(figure):
    """The narrowest cases a layout meets, the header whole with three chips and a score bug,
    under a short title and under the longest a layer gives, come out at one of SIZES with the
    pitch keeping MIN_PITCH of the height at the least; where a long title of one's own would
    leave it less, under an upright half's band or two rows of band, the canvas fails naming what
    to shorten. The column takes both long titles in every medium but the poster's, whose type
    asks for a larger figure; `size` fixes one, by name or in inches, and an unknown one fails."""
    import matplotlib.pyplot as plt

    def lay(title, **kw):
        # closed once laid out: the narrow cases under three titles outnumber pyplot's 20 figures
        c = canvas.canvas(105, 68, title, chips=CHIPS, bug=BUG, **kw)
        plt.close(c.fig)
        fw, fh = c.fig.get_size_inches()
        e = c.edges
        assert "size" in kw or (fw, fh) in canvas.SIZES.values()
        assert e[3] - e[1] >= canvas.MIN_PITCH * fh and 0 <= e[0] < e[2] <= fw
        return c
    squeezed = ({"window": "right"}, {"legend": "bottom", "legend_rows": 2})
    for kw in NARROW:
        lay("Shape of the block", **kw)
        lay(LONGEST, **kw)
        if kw in squeezed:
            with pytest.raises(ValueError, match="shorten them"):
                canvas.canvas(105, 68, OWN, chips=CHIPS, bug=BUG, **kw)
        else:
            lay(OWN, **kw)
    for medium in ("paper", "notebook", "talk"):
        lay(LONGEST, legend="side", theme=Theme().context(medium))
        lay(OWN, legend="side", theme=Theme().context(medium))
    lay("Shape of the block", legend="side", theme=Theme().context("poster"))
    with pytest.raises(ValueError, match="larger size"):
        canvas.canvas(105, 68, LONGEST, chips=CHIPS, bug=BUG, legend="side",
                      theme=Theme().context("poster"))
    assert tuple(lay("x", legend="side", size="4:3").fig.get_size_inches()) == canvas.SIZES["4:3"]
    assert tuple(lay("x", legend=False, size=(7.0, 4.0)).fig.get_size_inches()) == (7.0, 4.0)
    with pytest.raises(ValueError, match="size"):
        canvas.canvas(105, 68, "x", size="A4")


def test_an_upright_half_s_band_lies_clear_of_the_pitch_past_the_halfway_line(figure):
    """Either half upright shows PAD_M of the other past the halfway line, its touchlines, its
    circle and whoever stands there, so the band starts GAP_IN under the last of it, flat or on
    turf; under the whole pitch, where nothing is drawn past the touchline, GAP_IN under that."""
    for kw in ({"window": "right"}, {"window": "left"}, {"window": "right", "turf": True}, {}):
        c = _canvas(figure, 105, 68, LONGEST, chips=CHIPS, bug=BUG, **kw)
        band, fh = c.legend.ax.get_position(), c.fig.get_size_inches()[1]
        low = _inches(c)[1] if c.turn else c.edges[1]
        assert band.y1 * fh + canvas.GAP_IN == pytest.approx(low), kw


def test_the_timeline_s_strip_lies_under_the_pitch_in_the_narrowest_cases(figure):
    """With a strip (`trackviz.viz.timeline.STRIP_IN`), under the column, no legend, an upright
    half with the column, and a band under a short title: the strip runs from the pitch's left
    line to its right one, GAP_IN under its bottom line, or under what an upright half shows past
    the halfway line, and over the band, and the pitch keeps MIN_PITCH of the height. Read off the
    rendered pixels with the column, the strip's ink starts on the left goal line, within two
    pixels at 100 dpi."""
    from trackviz.viz import timeline
    s = timeline.STRIP_IN
    for kw in ({"legend": "side"}, {"legend": False}, {"window": "right", "legend": "side"},
               {"legend": "bottom"}):
        title = "Pressure" if kw.get("legend") == "bottom" else LONGEST
        c = _canvas(figure, 105, 68, title, chips=CHIPS, bug=BUG, strip=s, **kw)
        e, fh = c.edges, c.fig.get_size_inches()[1]
        x, y, w, h = c.strip
        assert e[3] - e[1] >= canvas.MIN_PITCH * fh
        assert (x, x + w, h) == pytest.approx((e[0], e[2], s))
        assert y + h + canvas.GAP_IN == pytest.approx(_inches(c)[1] if c.turn else e[1])
        if c.legend and c.legend.flow == "across":
            band = c.legend.ax.get_position()
            assert (band.y0 + band.height) * fh + canvas.GAP_IN == pytest.approx(y)
    t = Theme(dpi=100)
    c = _canvas(figure, 105, 68, "Pressure", theme=t, legend="side", strip=s)
    c.fig.set_dpi(100)
    ax = c.fig.add_axes([c.strip[0] / c.fig.get_figwidth(), c.strip[1] / c.fig.get_figheight(),
                         c.strip[2] / c.fig.get_figwidth(), c.strip[3] / c.fig.get_figheight()])
    ax.set_axis_off()
    ax.plot([0, 1], [0.5, 0.5], color=t.palette.ink, lw=2, solid_capstyle="butt")
    ax.set_xlim(0, 1)
    _, ink = _pixels(c)
    h = ink.shape[0]
    rows = slice(int(h - (c.strip[1] + c.strip[3]) * 100), int(h - c.strip[1] * 100))
    cols = np.flatnonzero(ink[rows].any(0))
    assert abs(cols[0] - c.edges[0] * 100) <= 2 and cols[-1] <= c.edges[2] * 100 + 2


def test_the_column_takes_what_the_frame_leaves_and_each_figure_the_size_it_fills_more(figure):
    """Beside a pitch as tall as the frame lets it be, from the left margin, the column reaches
    the right margin, LEGEND_IN wide at the least; under a band or with no legend the pitch sits
    centred in a 4:3 frame. Each canvas takes the one of SIZES its pitch fills more than the
    other, as the eye sees it."""
    side = _canvas(figure, 105, 68, "Shape of the block", legend="side")
    fw, fh = side.fig.get_size_inches()
    box = side.legend.ax.get_position()
    assert (box.x0 + box.width) * fw == pytest.approx(fw - canvas.RIGHT_IN)
    assert box.width * fw > canvas.LEGEND_IN and side.edges[0] == pytest.approx(canvas.LEFT_IN)
    for c in (_canvas(figure, 105, 68, "Shape of the block"),
              _canvas(figure, 105, 68, "Shape of the block", legend=False)):
        fw, fh = c.fig.get_size_inches()
        assert (fw, fh) == canvas.SIZES["4:3"] and c.edges[0] == pytest.approx(fw - c.edges[2])

    def share(c):
        e, (w, h) = c.edges, c.fig.get_size_inches()
        return (e[2] - e[0]) * (e[3] - e[1]) / (w * h)
    for kw in ({"legend": "side"}, {"legend": "bottom"}, {"legend": False}):
        chosen = _canvas(figure, 105, 68, "Shape of the block", **kw)
        other = next(k for k, v in canvas.SIZES.items()
                     if v != tuple(chosen.fig.get_size_inches()))
        assert share(chosen) > share(_canvas(figure, 105, 68, "Shape of the block", size=other,
                                             **kw))


def test_a_lying_window_s_header_and_footer_line_up_on_the_whole_pitch_s_box(figure):
    """Read off the rendered pixels at 100 dpi: a window lying in the box the whole pitch takes,
    narrower than it, starts right of that box's left line, and the title and the caption start
    on the line, as on the whole pitch's figure; within two pixels."""
    c = _canvas(figure, 105, 68, "Sydney control the space", caption="Tracking at 10 fps",
                theme=Theme(dpi=100), window=(10, 55.5, -20, 20))
    c.fig.set_dpi(100)
    _, ink = _pixels(c)
    h = ink.shape[0]
    left, bottom, _, top = (v * 100 for v in c.edges)
    assert _inches(c)[0] > c.edges[0] + 0.5
    assert abs(np.flatnonzero(ink[:int(h - top - 5)].any(0))[0] - left) <= 2
    assert abs(np.flatnonzero(ink[int(h - bottom + 5):].any(0))[0] - left) <= 2


def test_the_grid_is_the_provider_s_channels_and_thirds_fainter_than_the_lines(figure):
    """Four lines along the pitch at the goal area's and the penalty area's sides and two across
    it at a sixth of the length, where docs/research/checks/channels_thirds.py finds the
    provider's labels split, as wide as the lines at GRID_ALPHA of their opacity; one of the two
    alone on request, none by default."""
    def grid(c):
        return [ln for ln in c.ax.lines if ln.get_gid() == "grid"]
    c = _canvas(figure, 104, 68, "x", theme=Theme().but(lines_alpha=0.8), grid=True)
    along = sorted(ln.get_ydata()[0] for ln in grid(c) if ln.get_ydata()[0] == ln.get_ydata()[1])
    across = sorted(ln.get_xdata()[0] for ln in grid(c) if ln.get_xdata()[0] == ln.get_xdata()[1])
    assert along == pytest.approx([-20.16, -9.16, 9.16, 20.16])
    assert across == pytest.approx([-104 / 6, 104 / 6])
    assert len(grid(c)) == 6 and all(
        ln.get_alpha() == pytest.approx(0.8 * pitch.GRID_ALPHA)
        and ln.get_linewidth() == pytest.approx(c.pitch.linewidth) for ln in grid(c))
    assert not grid(_canvas(figure, 104, 68, "x"))
    assert len(grid(_canvas(figure, 104, 68, "x", grid="thirds"))) == 2
    with pytest.raises(ValueError, match="grid"):
        canvas.canvas(104, 68, "x", grid="lanes")


def test_the_turf_alternates_its_bands_from_the_goal_line(figure):
    c = _canvas(figure, 105, 68, "A title", turf=True)
    bands = [p for p in c.ax.patches if p.get_facecolor()[:3] == pytest.approx(
        style.srgb([c.theme.palette.turf_dark])[0], abs=1e-3)]
    starts = sorted(round(p.get_x(), 6) for p in bands if p.get_x() > -52.5)
    assert np.allclose(np.diff(starts), 2 * pitch.STRIPE_M)
    assert starts[0] == pytest.approx(-52.5 + pitch.STRIPE_M)


def test_the_header_footer_and_legend_carry_what_they_are_given(figure):
    t = Theme.preset("trackviz", "dark")
    c = _canvas(figure, 105, 68, "Sydney control the space", chips=("A-League 2024/25",),
                caption="Tracking at 10 fps", theme=t)
    texts = [x.get_text() for x in c.fig.texts]
    assert "Sydney control the space" in texts and "Tracking at 10 fps" in texts
    assert t.credit in texts
    title = next(x for x in c.fig.texts if x.get_text() == "Sydney control the space")
    assert title.get_fontsize() == pytest.approx(t.font("title")["size"])
    from matplotlib.offsetbox import AnnotationBbox
    assert sum(isinstance(a, AnnotationBbox) for a in c.fig.artists) == 1
    assert c.legend is not None and c.legend.flow == "across"
    bare = _canvas(figure, 105, 68, "x", legend=False, theme=t.but(logo=False))
    side = _canvas(figure, 105, 68, "x", legend="side", theme=t)
    assert bare.legend is None and not any(isinstance(a, AnnotationBbox)
                                           for a in bare.fig.artists)
    assert side.legend.flow == "down"
    # the band and no legend leave the pitch the most of a 4:3 frame, the column of a 16:9 one
    assert (tuple(c.fig.get_size_inches()) == tuple(bare.fig.get_size_inches())
            == canvas.SIZES["4:3"])
    assert tuple(side.fig.get_size_inches()) == canvas.SIZES["16:9"]
    with pytest.raises(ValueError, match="legend"):
        canvas.canvas(105, 68, "x", legend="top")
    plain = _canvas(figure, 105, 68, "x", theme=t.but(credit=""))
    assert t.credit not in [x.get_text() for x in plain.fig.texts]
    assert "" not in [x.get_text() for x in plain.fig.texts]


def test_a_chip_is_its_text_tracked_and_padded_in_its_shape():
    """The tracked text is as wide as the untracked plus the tracking between letters; a pill is a
    rounded box, a chamfer a polygon of five corners."""
    t = Theme()
    kw = t.font("chip")
    _, plain = furniture.tracked("A-LEAGUE", kw, 0.0)
    _, spaced = furniture.tracked("A-LEAGUE", kw, 0.08)
    assert spaced - plain == pytest.approx(0.08 * kw["size"] * 7)
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon
    for theme, shape in ((t, FancyBboxPatch), (t.but(chip="chamfer"), Polygon)):
        fig = plt.figure(figsize=(4, 1))
        right = furniture.chip(fig, 10, 36, "Round 17", theme)
        box = fig.artists[0]
        assert isinstance(box, shape) and right > 10
        if shape is Polygon:
            assert len(box.get_xy()) == 6          # five corners, the path closed
        plt.close(fig)


@pytest.mark.parametrize("family", ["Chakra Petch", "Inter"])
def test_letters_keep_the_font_s_advances_with_one_family_alone(family):
    """A family given alone sets its letters as it does at the head of a list. Alone, matplotlib
    caches one face for the measuring and the drawing, and the drawing sets a size of its own."""
    alone, listed = ({"family": f, "weight": 600, "style": "normal", "size": 9}
                     for f in ([family], [family, "DejaVu Sans"]))
    for text in ("A-LEAGUE 2024/25", "Sydney FC 1–0 Adelaide United"):
        wide, right = (furniture.tracked(text, kw, 0.05)[1] for kw in (alone, listed))
        assert wide == pytest.approx(right)
        assert 0.4 < wide / len(text) / 9 < 0.9      # em a letter, the spacing in


def test_the_legend_stacks_its_rows_down_the_column(figure):
    c = _canvas(figure, 105, 68, "x", legend="side")
    lg = c.legend
    tops = []
    for add in (lambda: lg.heading("Pitch control"),
                lambda: lg.ramp(c.theme.sequential("vision"), "Hidden", "In view", "What he sees"),
                lambda: lg.swatch(c.theme.colour("offside_line"), "Offside line"),
                lambda: lg.swatch(c.theme.colour("offside_line"), "Estimated", dashed=True),
                lambda: lg.swatch(c.theme.colour("offside_position"), "Offside position", "dot"),
                lambda: lg.ball(), lambda: lg.direction("left"),
                lambda: lg.comet(c.theme.palette.ink, "The last 3 s"),
                lambda: lg.comet(c.theme.palette.ink, "The next 1 s", ahead=True),
                lambda: lg.arrow(c.theme.palette.ink, "1 s at this speed")):
        add()
        tops.append(lg.y)
    assert all(np.diff(tops) < 0) and tops[-1] > 0
    assert len(lg.ax.images) == 3


def test_a_key_too_long_for_the_column_breaks_onto_lines_and_its_row_grows(figure):
    """Down the column, words wider than the room beside a key break at spaces onto lines that
    together are the words, none past the column's right edge, and the next key starts under
    them."""
    c = _canvas(figure, 105, 68, "x", legend="side")
    lg = c.legend
    words = "Most dangerous, the highest xThreat of every option on offer at the frame"
    lg.swatch(c.theme.colour("pressure"), words)
    lg.swatch(c.theme.colour("accent"), "Safest")
    lines = [x for x in lg.ax.texts if x.get_text() != "Safest"]
    assert len(lines) >= 2 and " ".join(x.get_text() for x in lines) == words
    c.fig.canvas.draw()
    renderer = c.fig.canvas.get_renderer()
    right = lg.ax.get_window_extent(renderer).x1
    assert all(x.get_window_extent(renderer).x1 <= right + 1 for x in lines)
    safest = next(x for x in lg.ax.texts if x.get_text() == "Safest")
    assert safest.get_position()[1] < min(x.get_position()[1] for x in lines)


def test_the_band_under_the_pitch_runs_its_keys_across_and_wraps(figure):
    """Each key starts past the last on the band's row; a key past the band's width opens its next
    row, and past its last row the band says it is full. A colour bar joins a group that has no
    key yet, its words after the heading."""
    c = _canvas(figure, 105, 68, "x", legend_rows=2)
    lg = c.legend
    lg.heading("Offside")
    lg.ramp(c.theme.sequential("vision"), "Low", "High", "What he sees")
    assert lg.group.get_text() == "Offside · What he sees" and len(lg.ax.images) == 1
    starts = []
    for _ in range(40):
        if lg.line:
            break
        starts.append(lg.x)
        lg.swatch(c.theme.colour("offside_line"), "Offside line")
    assert lg.line == 1 and all(np.diff(starts) > 0) and starts[-1] < lg.width_pt
    with pytest.raises(ValueError, match="full"):
        for _ in range(40):
            lg.swatch(c.theme.colour("offside_line"), "Offside line")


def test_the_ink_measured_once_is_the_ink_of_the_text_as_set():
    """`furniture.ink`, remembered per text and face, gives what a fresh TextPath measures, with
    the family named as a list or alone, and the same answer when asked again."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    kw = Theme().font("title")
    for family in (list(kw["family"]), kw["family"][0]):
        face = kw | {"family": family}
        e = TextPath((0, 0), "Attackers in an offside", size=face["size"], prop=FontProperties(
            family=family, weight=face["weight"], style=face["style"])).get_extents()
        first = furniture.ink("Attackers in an offside", face)
        assert first == pytest.approx((e.x0, e.y0, e.x1, e.y1))
        assert furniture.ink("Attackers in an offside", face) == first


def test_a_cased_dashed_line_puts_its_dashes_inside_the_casings():
    """Equal absolute dash lengths for the line and its casing: matplotlib multiplies each pattern
    by its own width."""
    line, case = 2.4, 4.0
    _, (on, off) = Theme.linestyle("estimated", line)
    _, (c_on, c_off) = Theme.linestyle("estimated", case, under=line)
    assert on * line == pytest.approx(c_on * case) and off * line == pytest.approx(c_off * case)
    assert Theme.linestyle("measured", case, under=line) == "solid"


def test_the_telstar_is_a_disc_and_six_pentagons(figure):
    c = _canvas(figure, 105, 68, "x", legend=False)
    arts = furniture.telstar(c.ax, 0, 0, 0.11)
    assert len(arts) == 7 and arts[0].get_radius() == 0.11


def test_a_figure_saves_at_its_size_times_the_dpi(figure, tmp_path):
    """No bbox trimming: the PNG is the figure's inches times the dpi, to the pixel matplotlib
    truncates a fractional width to."""
    import PIL.Image
    c = _canvas(figure, 105, 68, "x", theme=Theme(dpi=50))
    out = c.save(tmp_path / "c.png")
    w, h = c.fig.get_size_inches()
    with PIL.Image.open(out) as png:
        got = png.size
    assert abs(got[0] - w * 50) < 1 and got[1] == h * 50


def _pixels(c):
    """The figure as pixels, drawn in its theme as `Canvas.save` draws it, and which of them carry
    ink: anything off the stage's colour."""
    with c.theme:
        c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(int)
    stage = np.array(style.srgb([c.theme.palette.stage])[0] * 255)
    return img, np.abs(img - stage).max(axis=2) > 24


def test_everything_lines_up_on_the_pitch_as_the_eye_sees_it(figure):
    """Read off the rendered pixels, not off the layout's own numbers: the header's first ink
    and the caption's start on the pitch's left goal line; the legend's colour bar ends on the
    figure's right edge, and the logo's ink and the credit start where the legend's text does,
    on the column's left edge, the logo's within that right edge; the legend's heading tops the
    pitch's top line; and the frame keeps one margin above the title, the logo's glow drawn beyond
    its ink, and below the caption, all within two pixels at 100 dpi."""
    from matplotlib.offsetbox import AnnotationBbox
    t = Theme(dpi=100)
    c = _canvas(figure, 105, 68, "Sydney control the space", chips=("A-League 2024/25",),
                caption="Tracking at 10 fps", theme=t, legend="side")
    c.legend.heading("Pitch control")
    c.legend.ramp(t.sequential("vision"), "Low", "High", "What the player sees")
    c.fig.set_dpi(100)
    img, ink = _pixels(c)
    solid = np.abs(img - np.array(style.srgb([t.palette.stage])[0] * 255)).max(axis=2) > 100
    h, w = ink.shape
    _, bottom, _, top = (v * 100 for v in c.edges)
    head = ink[:int(h - top - 5)]
    line_row = ink[int(h - top + 0.1 * (top - bottom))]
    goal_line = np.flatnonzero(line_row)[0]
    assert abs(np.flatnonzero(head.any(0))[0] - goal_line) <= 2
    foot = ink[int(h - bottom + 5):]
    assert abs(np.flatnonzero(foot.any(0))[0] - goal_line) <= 2
    edge = w - canvas.RIGHT_IN * 100
    column = c.legend.ax.get_position().x0 * w
    near = int(column) - 30
    logo_cols = near + np.flatnonzero(solid[:int(h - top - 5), near:].any(0))
    assert abs(logo_cols[0] - column) <= 2 and logo_cols[-1] + 1 <= edge + 2
    credit_cols = near + np.flatnonzero(foot[:, near:].any(0))
    assert abs(credit_cols[0] - column) <= 2
    below_header = int(h - top) - 10
    legend = ink[below_header:int(h - bottom), int(column):]
    assert abs(below_header + np.flatnonzero(legend.any(1))[0] - (h - top)) <= 2
    assert abs(np.flatnonzero(legend.any(0))[-1] + int(column) + 1 - edge) <= 2
    margin = canvas.PAD_TOP_IN * 100
    logo = next(a for a in c.fig.artists if isinstance(a, AnnotationBbox)).get_window_extent()
    assert abs(np.flatnonzero(ink[:, :int(logo.x0)].any(1))[0] - margin) <= 2
    assert abs(h - 1 - np.flatnonzero(ink.any(1))[-1] - margin) <= 2


def test_the_band_under_the_pitch_lines_up_on_the_pitch_as_the_eye_sees_it(figure):
    """With the legend under the pitch, read off the rendered pixels: the band's ink starts on the
    left goal line and stays inside the right one, its first heading's top GAP_IN under the pitch's
    bottom line; the logo and the credit end on the right goal line; all within two pixels at
    100 dpi."""
    t = Theme(dpi=100)
    c = _canvas(figure, 105, 68, "Sydney control the space", chips=("A-League 2024/25",),
                caption="Tracking at 10 fps", theme=t)
    c.legend.heading("Pitch control")
    c.legend.ramp(t.sequential("vision"), "Low", "High", "What the player sees")
    c.legend.heading("Tracking")
    c.legend.ball()
    c.fig.set_dpi(100)
    _, ink = _pixels(c)
    h, w = ink.shape
    left, bottom, right, top = (v * 100 for v in c.edges)
    _, low, _, high = furniture.ink("Hg", t.font("caption"))
    foot_top = (canvas.PAD_BOTTOM_IN + (high - low) / 72 + canvas.PAD_IN) * 100
    band = ink[int(h - bottom + 5):int(h - foot_top)]
    cols = np.flatnonzero(band.any(0))
    assert abs(cols[0] - left) <= 2 and cols[-1] <= right + 2
    first = int(h - bottom + 5) + np.flatnonzero(band.any(1))[0]
    assert abs(first - (h - bottom + canvas.GAP_IN * 100)) <= 2
    head = ink[:int(h - top - 5)]
    assert abs(np.flatnonzero(head.any(0))[-1] + 1 - right) <= 2
    foot = ink[int(h - foot_top) + 2:]
    assert abs(np.flatnonzero(foot.any(0))[-1] + 1 - right) <= 2
    assert abs(np.flatnonzero(foot.any(0))[0] - left) <= 2


def test_a_crest_and_a_logo_of_ones_own_take_their_places(figure, tmp_path):
    """A club's crest starts on the pitch's left line, as tall as the title and chips, and the
    title moves along for it; a logo of one's own ends on the pitch's right line, over the band,
    in place of trackviz's."""
    import PIL.Image
    crest, logo = tmp_path / "crest.png", tmp_path / "logo.png"
    PIL.Image.new("RGBA", (200, 240), (220, 30, 30, 255)).save(crest)
    PIL.Image.new("RGBA", (300, 100), (30, 200, 30, 255)).save(logo)
    t = Theme(dpi=100, logo=logo)
    c = _canvas(figure, 105, 68, "Title", theme=t, crest=str(crest))
    c.fig.set_dpi(100)
    img, ink = _pixels(c)
    h, w = ink.shape
    left, _, _, top = (v * 100 for v in c.edges)
    head = slice(0, int(h - top) - 10)
    red = (img[head, :, 0] > 180) & (img[head, :, 1] < 80)
    green = (img[head, :, 1] > 150) & (img[head, :, 0] < 80)
    cols = np.flatnonzero(red.any(0))
    assert abs(cols[0] - left) <= 2
    assert abs(red.any(1).sum() - furniture.metrics(t)["block"] / 72 * 100) <= 2
    title = next(x for x in c.fig.texts if x.get_text() == "Title")
    title_left = title.get_window_extent().x0
    assert title_left > cols[-1]
    assert abs(np.flatnonzero(green.any(0))[-1] + 1 - c.edges[2] * 100) <= 2


def test_the_logo_s_ink_is_one_and_a_half_titles_tall_and_tops_the_title_in_either_mode(figure):
    """Read off the pixels at 100 dpi inside the drawn logo: the rows whose ink stands off the
    stage are LOGO_SCALE times the title's size in both modes, the dark one's glow drawn round them
    and not counted, and the first of them is the title's capitals' top, one margin under the
    figure's top, so the logo sits boxed in the top right corner; within two pixels."""
    from matplotlib.offsetbox import AnnotationBbox
    for mode in ("dark", "light"):
        t = Theme(palette=style.palette("trackviz", mode), dpi=100)
        c = _canvas(figure, 105, 68, "Short title", theme=t)
        c.fig.set_dpi(100)
        img, _ = _pixels(c)
        box = next(a for a in c.fig.artists if isinstance(a, AnnotationBbox)).get_window_extent()
        h = img.shape[0]
        logo = img[int(h - box.y1):int(h - box.y0) + 1, int(box.x0):int(box.x1) + 1]
        stage = np.array(style.srgb([t.palette.stage])[0] * 255)
        rows = np.flatnonzero((np.abs(logo - stage).max(-1) > 100).any(1))
        expected = furniture.LOGO_SCALE * t.font("title")["size"] * 100 / 72
        assert abs(rows[-1] - rows[0] + 1 - expected) <= 2, mode
        assert abs(int(h - box.y1) + rows[0] - canvas.PAD_TOP_IN * 100) <= 2, mode


def test_a_long_title_stops_where_the_logo_starts_on_even_lines(figure):
    """Read off the drawn text and logo at 100 dpi, in either mode, whose logos differ in width:
    a title too long for the header breaks into two lines that together are the title, the right
    of their box short of the logo's left, the two within a third of the longer's width of each
    other; the header grows for them, so the figure keeps its size and the pitch shrinks."""
    from matplotlib.offsetbox import AnnotationBbox
    words = "Attackers in an offside position and the line that sets it at the pass"
    for mode in ("dark", "light"):
        t = Theme(palette=style.palette("trackviz", mode), dpi=100)
        c = _canvas(figure, 105, 68, words, chips=("A-League 2024/25",), theme=t)
        short = _canvas(figure, 105, 68, "Shape of the block", chips=("A-League 2024/25",), theme=t)
        c.fig.set_dpi(100)
        c.fig.canvas.draw()
        renderer = c.fig.canvas.get_renderer()
        lines = [x for x in c.fig.texts if x.get_text() and x.get_text() in words]
        assert len(lines) == 2 and " ".join(x.get_text() for x in lines) == words
        boxes = [x.get_window_extent(renderer) for x in lines]
        logo = next(a for a in c.fig.artists if isinstance(a, AnnotationBbox))
        assert max(b.x1 for b in boxes) < logo.get_window_extent(renderer).x0
        assert abs(boxes[0].width - boxes[1].width) < max(b.width for b in boxes) / 3
        assert tuple(c.fig.get_size_inches()) == tuple(short.fig.get_size_inches())
        assert c.edges[3] - c.edges[1] < short.edges[3] - short.edges[1]


def test_a_long_caption_stops_where_the_credit_starts_on_even_lines(figure):
    """Read off the drawn text at 100 dpi: a caption too long for the footer breaks into lines
    that together are the caption, the right of their box short of the credit's left, within a
    third of the longest's width of each other, the last on the credit's baseline; the footer
    grows for them, so the figure keeps its size and the pitch shrinks."""
    words = ("Wider means more threat and more solid more likely to arrive. xThreat and xPass "
             "by SkillCorner, the completion of a pass by accessible-space")
    t = Theme(dpi=100)
    c = _canvas(figure, 105, 68, "A title", caption=words, theme=t)
    short = _canvas(figure, 105, 68, "A title", caption="Tracking at 10 fps", theme=t)
    c.fig.set_dpi(100)
    c.fig.canvas.draw()
    renderer = c.fig.canvas.get_renderer()
    lines = sorted((x for x in c.fig.texts if x.get_text() and x.get_text() in words),
                   key=lambda x: -x.get_position()[1])
    assert len(lines) >= 2 and " ".join(x.get_text() for x in lines) == words
    credit = next(x for x in c.fig.texts if x.get_text() == t.credit)
    boxes = [x.get_window_extent(renderer) for x in lines]
    assert max(b.x1 for b in boxes) < credit.get_window_extent(renderer).x0
    assert max(b.width for b in boxes) - min(b.width for b in boxes) < max(
        b.width for b in boxes) / 3
    assert lines[-1].get_position()[1] == pytest.approx(credit.get_position()[1])
    assert tuple(c.fig.get_size_inches()) == tuple(short.fig.get_size_inches())
    assert c.edges[3] - c.edges[1] < short.edges[3] - short.edges[1]


def test_the_score_bug_sits_under_the_chips_with_both_kits(figure, monkeypatch):
    """The bug takes a row of its own under the chips, from the chips' left edge: its box and its
    two kit bars, in the teams' shirts, share one middle, a chip's height and the gap between two
    chips under the chip's. The teams, the score and the clock are set as vector paths, one per
    piece."""
    from matplotlib.patches import FancyBboxPatch, PathPatch
    real, set_as_paths = furniture.tracked, []

    def spy(text, *args):
        set_as_paths.append(text)
        return real(text, *args)

    monkeypatch.setattr(furniture, "tracked", spy)
    bug = {"teams": ("Sydney FC", "Adelaide United"), "score": (1, 0), "clock": "2H 45:15",
           "kits": ("#60afff", "#ffff00")}
    c = _canvas(figure, 105, 68, "x", chips=("Round 17",), bug=bug)
    boxes = [a for a in c.fig.artists if isinstance(a, FancyBboxPatch)]
    assert len(boxes) == 4
    chip, rest = boxes[0], boxes[1:]
    middle = {round(b.get_y() + b.get_height() / 2, 6) for b in rest}
    assert len(middle) == 1
    m = furniture.metrics(c.theme, 2)
    below = chip.get_y() + chip.get_height() / 2 - middle.pop()
    assert below == pytest.approx(m["chip"] + m["between"])
    box = max(rest, key=lambda b: b.get_width())
    assert box.get_x() == pytest.approx(chip.get_x())
    # one chip, narrower than the bug: the chip takes the bug's width
    assert chip.get_width() == pytest.approx(box.get_width())
    # three chips, wider than a short bug: the bug takes the chips' row
    many = _canvas(figure, 105, 68, "x", chips=("A-League 2024/25", "Round 17", "1 Feb 2025"),
                   bug={**bug, "teams": ("SYD", "ADL")})
    boxes = [a for a in many.fig.artists if isinstance(a, FancyBboxPatch)]
    left, right = boxes[0].get_x(), boxes[2].get_x() + boxes[2].get_width()
    widest = max(boxes[3:], key=lambda b: b.get_width())
    assert widest.get_x() == pytest.approx(left) and widest.get_width() == pytest.approx(
        right - left)
    for kit in bug["kits"]:
        assert any(np.allclose(b.get_facecolor()[:3], style.srgb([kit])[0], atol=1e-3)
                   for b in boxes)
    assert {"Sydney FC", "1–0", "Adelaide United", "2H 45:15"} <= set(set_as_paths)
    assert sum(isinstance(a, PathPatch) for a in c.fig.artists) == 1 + 4


@requires_data
def test_a_scene_canvas_names_the_score_and_the_clock_of_its_frame(figure, monkeypatch):
    """At frame 28183 of 1996435 the bug carries Sydney FC 1-0 Adelaide United at 2H 45:15, in
    the teams' shirts, as `Scene` counts the goals and reads the clock."""
    from trackviz.kitcolours import match_kits
    from trackviz.scene import Scene
    real, got = furniture.scorebug, {}

    def spy(fig, x, y, **kw):
        got.update(kw)
        return real(fig, x, y, **kw)

    monkeypatch.setattr(furniture, "scorebug", spy)
    scene = Scene.load(1996435)
    figure.append(canvas.scene_canvas(scene, 28183, "x"))
    kits = match_kits(scene.match.sheet, style.avoid(style.palette()))
    assert got["teams"] == ("Sydney FC", "Adelaide United") and got["score"] == (1, 0)
    assert got["clock"] == "2H 45:15" and got["kits"] == (kits["home"].shirt, kits["away"].shirt)


def test_an_empty_chip_is_left_out(figure):
    """A sheet with no round's name gives an empty chip, which the header does not draw."""
    from matplotlib.patches import FancyBboxPatch
    c = _canvas(figure, 105, 68, "x", chips=("A-League 2024/25", "", "1 Feb 2025"))
    assert sum(isinstance(a, FancyBboxPatch) for a in c.fig.artists) == 2


@requires_data
def test_a_figure_draws_any_layers_by_what_they_return_with_their_keys(figure):
    """At frame 28183 of 1996435: Pressing Intensity, then the movement as a second layer, each
    output keyed under its own heading or its layer's name, titled by the first and credited by
    both; beside the pitch, the pressure's table; two fields at once are refused, and a value per
    frame from a layer of one's own is drawn on the timeline under the pitch, keyed in the column
    beside it."""
    pytest.importorskip("unravel")                       # Pressing Intensity
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    pressing, movement = layers.get("pressing_intensity"), layers.get("movement")
    c = canvas.figure(scene, 28183, [pressing, movement])
    figure.append(c)
    texts = [x.get_text() for x in c.legend.ax.texts]
    for words in ("Chance a defender reaches each attacker", "Pressure on each attacker",
                  "Movement",
                  "So far", f"Velocity, {canvas.paths.ARROW_S:g} s of travel"):
        assert words in texts
    page = " ".join(x.get_text() for x in c.fig.texts)
    assert set(pressing.title(scene.at(28183)).split()) <= set(page.split())
    # the caption wraps onto even lines, so each credit's words are read off the page
    assert set(pressing.credit().split()) | set(movement.credit().split()) <= set(page.split())
    side = canvas.figure(scene, 28183, [pressing], legend="side")
    figure.append(side)
    assert {"Pressure", "Pressers"} <= {x.get_text() for x in side.legend.ax.texts}
    assert side.legend.cells

    class Count(layers.Layer):
        name, citation, licence, verdict, provenance, recomputes = (
            "count", "a test", "MIT", "IMPLEMENT", "derived", True)

        def compute(self, ctx):
            return layers.PerFrame(value=float(len(ctx.players)))

    counted = canvas.figure(scene, 28183, [Count()])
    figure.append(counted)
    assert counted.strip is not None and counted.legend.flow == "down"
    assert {"Count", "So far", "Next"} <= {x.get_text() for x in counted.legend.ax.texts}
    pytest.importorskip("databallpy")
    pytest.importorskip("accessible_space")
    with pytest.raises(ValueError, match="two fields"):
        canvas.figure(scene, 28183, [layers.get("accessible_space"),
                                     layers.get("pitch_control")])


@requires_data
def test_a_figure_keys_the_carriers_ring_last_on_a_frame_that_has_a_carrier(figure):
    """At frame 28168 of 1996435 a player is on the ball: the legend ends on "On the ball", under
    the pitch and beside it, unless `carrier` is False; at 28183 the ball is in flight, no token
    is ringed and nothing is keyed."""
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)

    def keys(frame, **kw):
        c = canvas.figure(scene, frame, [layers.get("movement")], **kw)
        figure.append(c)
        return [x.get_text() for x in c.legend.ax.texts]

    assert keys(28168)[-1] == keys(28168, legend="side")[-1] == canvas.ON_THE_BALL
    assert canvas.ON_THE_BALL not in keys(28168, carrier=False)
    assert canvas.ON_THE_BALL not in keys(28183)


@requires_data
def test_a_figure_writes_the_ball_s_height_only_when_asked(figure):
    """At frame 141 of 1996435 the ball is 4.77 m up: its shadow alone says so by default, and
    `ball_height=True` writes the height by it."""
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)

    def words(**kw):
        c = canvas.figure(scene, 141, [layers.get("movement")], **kw)
        figure.append(c)
        return [x.get_text() for x in c.ax.texts]

    assert "4.8 m" not in words() and "4.8 m" in words(ball_height=True)


@requires_data
def test_a_figure_keeps_words_off_the_pitch_unless_tags_asks_for_them(figure):
    """The pitch keeps the marks alone and the legend says what they are: by default no tag is
    drawn for the passing options' edged lanes at 28163 or the runs' types at 28168, and
    `tags=True` draws both. A run's values at its passing moment, 26350, list their table inside
    the column beside the pitch, the outcome's words included."""
    pytest.importorskip("accessible_space")              # the passing options' xC
    from matplotlib.patches import FancyBboxPatch

    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)

    def drawn(name, frame, **kw):
        c = canvas.figure(scene, frame, [layers.get(name)], legend="side", **kw)
        figure.append(c)
        return sum(isinstance(a, FancyBboxPatch) for a in c.ax.patches), c

    for name, frame in (("passing_options", 28163), ("runs", 28168)):
        assert drawn(name, frame)[0] == 0 and drawn(name, frame, tags=True)[0] > 0
    valued = canvas.figure(scene, 26350, [layers.get("runs", moment=True, values=True)],
                           legend="side")
    figure.append(valued)
    assert {"xT", "xPass", "Outcome"} <= {x.get_text() for x in valued.legend.ax.texts}


@requires_data
def test_a_figure_puts_its_legend_and_takes_its_size_by_what_it_draws(figure):
    """On 1996435: pitch control's keys and the runs' at 28168 fit a row of band, a 4:3 figure;
    the passing options list a table, the column of a 16:9 one; talk's type leaves the band's
    title no room and the column takes it; legend=False draws none; and an upright half's 4:3
    column, too narrow for the options' outcome table at 28163, gives way to the 16:9 one, unless
    the size is fixed."""
    pytest.importorskip("databallpy")
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)

    def drawn(frame, layer, **kw):
        c = canvas.figure(scene, frame, [layer], **kw)
        figure.append(c)
        return tuple(c.fig.get_size_inches()), c.legend.flow if c.legend else None, c.turn
    control, options = layers.get("pitch_control"), layers.get("passing_options")
    assert drawn(28183, control) == drawn(28168, layers.get("runs")) == (
        canvas.SIZES["4:3"], "across", 0)
    assert drawn(28163, options) == (canvas.SIZES["16:9"], "down", 0)
    assert drawn(28183, control, theme=Theme().context("talk"))[1] == "down"
    assert drawn(28183, control, legend=False)[1] is None
    outcome = layers.get("passing_options", outcome=True)
    assert drawn(28163, outcome, window="right") == (canvas.SIZES["16:9"], "down", 1)
    with pytest.raises(furniture.TableFull):
        canvas.figure(scene, 28163, [outcome], window="right", size="4:3")


@requires_data
def test_a_table_too_large_for_either_column_fails_once_both_sizes_are_tried(monkeypatch):
    """A table that fits neither size's column, and lists no row cut short, fails after one
    canvas of each size and one more that tries to list what fits, every figure closed, rather
    than going from one size to the other without end."""
    pytest.importorskip("accessible_space")              # the passing options' xC
    import matplotlib.pyplot as plt

    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    sizes, real = [], canvas.scene_canvas

    def counted(*args, **kwargs):
        c = real(*args, **kwargs)
        sizes.append(tuple(float(v) for v in c.fig.get_size_inches()))
        return c

    def full(self, *args, **kwargs):
        raise furniture.TableFull("the table fits no column")
    monkeypatch.setattr(canvas, "scene_canvas", counted)
    monkeypatch.setattr(furniture.Legend, "table", full)
    open_before = plt.get_fignums()
    with pytest.raises(furniture.TableFull):
        canvas.figure(scene, 28163, [layers.get("passing_options")])
    assert sorted(set(sizes)) == sorted(canvas.SIZES.values()) and len(sizes) == 3
    assert plt.get_fignums() == open_before


@requires_data
def test_a_table_no_size_holds_lists_the_rows_that_fit_and_how_many_are_left_out(figure):
    """At 28182 of 1996435 the marking lists 14 pairs, more than either size's column holds: the
    figure lists the first that fit, the most certain as the table sorts them, and a line under
    them says how many it leaves out."""
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    lay = layers.get("marking")
    pairs = layers.run(lay, scene.at(28182))[0].pairs
    c = canvas.figure(scene, 28182, [lay])
    figure.append(c)
    n = c.legend.listed
    assert len(pairs) == 14 and 0 < n < 14
    assert furniture.TABLE_MORE.format(n=14 - n) in [x.get_text() for x in c.legend.ax.texts]


@requires_data
def test_keys_past_the_column_s_foot_take_rows_from_a_table_that_fits(figure, monkeypatch):
    """At 28158 of 1996435 the pairs of Pressing Intensity fit a 16:9 figure's column and the keys
    under them run past its foot: the table gives up a row a try until they fit, where one that
    only a table too long made shorter drew the same figure without end."""
    pytest.importorskip("unravel")
    from trackviz import layers
    from trackviz.scene import Scene
    scene, lay = Scene.load(1996435), layers.get("pressing_intensity")
    tries, real = [], canvas.scene_canvas

    def counted(*args, **kwargs):
        tries.append(1)
        assert len(tries) < 20, "the figure draws the same table without end"
        return real(*args, **kwargs)
    monkeypatch.setattr(canvas, "scene_canvas", counted)
    c = canvas.figure(scene, 28158, [lay], size="16:9")
    figure.append(c)
    left_out = [x.get_text() for x in c.legend.ax.texts if "not listed" in x.get_text()]
    assert c.legend.listed > 0 and len(left_out) == 1


@requires_data
def test_an_upright_half_draws_the_frame_turned_and_the_model_on_it_as_tracked(figure):
    """At the corner received at 16292 of 1996435 the right half stands upright: each player's
    token sits at his position turned a quarter (`turn.context`), and the pitch control computed
    on the frame as tracked is drawn over the turned grid (`turn.output`)."""
    pytest.importorskip("databallpy")
    from matplotlib.patches import Circle

    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    control = layers.get("pitch_control")
    c = canvas.figure(scene, 16292, [control], window="right")
    figure.append(c)
    assert c.turn == 1
    see = turn.context(scene.at(16292), c.turn)
    centres = np.array([p.center for p in c.ax.patches if isinstance(p, Circle)])
    for xy in see.players[["x", "y"]].to_numpy(float):
        assert np.hypot(*(centres - xy).T).min() < 1e-9
    (field,) = (o for o in layers.run(control, scene.at(16292))
                if isinstance(o, layers.Surface))
    grid = turn.output(field, c.turn)
    dx, dy = grid.x[1] - grid.x[0], grid.y[1] - grid.y[0]
    assert c.ax.images[0].get_extent() == pytest.approx(
        [grid.x[0] - dx / 2, grid.x[-1] + dx / 2, grid.y[0] - dy / 2, grid.y[-1] + dy / 2])


def test_a_note_is_a_line_with_no_key_its_value_on_the_column_s_right_edge(figure):
    """Down the column a note's words start on its left edge and its value ends on its right
    one, read off the drawn text within two pixels, in a row of its own; words too long for the
    column break onto lines that together are the words; and a note past the column's foot fails
    as a key does. Across the band the two run on as one, and the next key starts past them."""
    c = _canvas(figure, 105, 68, "x", legend="side")
    lg = c.legend
    before = lg.y
    lg.note("Real frame", "8.0 m²")
    assert before - lg.y == pytest.approx(furniture.ROW * c.theme.size)
    words, value = lg.ax.texts
    assert (words.get_text(), value.get_text()) == ("Real frame", "8.0 m²")
    with c.theme:
        c.fig.canvas.draw()
        renderer = c.fig.canvas.get_renderer()
        box = lg.ax.get_window_extent(renderer)
        assert abs(words.get_window_extent(renderer).x0 - box.x0) <= 2
        assert abs(value.get_window_extent(renderer).x1 - box.x1) <= 2
    long = "The provider's models whose definition is not written are not offered on this frame"
    lg.note(long)
    lines = lg.ax.texts[2:]
    assert len(lines) >= 2 and " ".join(x.get_text() for x in lines) == long
    with pytest.raises(furniture.TableFull, match="foot"):
        for _ in range(60):
            lg.note("Off-ball runs")
    band = _canvas(figure, 105, 68, "x").legend
    band.note("Off-ball runs", "x")
    assert [x.get_text() for x in band.ax.texts] == ["Off-ball runs x"] and band.x > 0


def test_a_table_s_token_is_the_pitch_s_own_up_to_its_row(figure):
    """A table's token is as large as the pitch draws it, and TABLE_TOKEN of a row at the most,
    since in a window of the pitch a token of the pitch's own size runs into the rows next to
    it."""
    from matplotlib.patches import Circle
    c = _canvas(figure, 105, 68, "x", legend="side")
    lg = c.legend
    row = ("#ffff00", "#ff0000", "20", ["9.0"], [False])
    lg.table(["Moved m"], [row, row], 10.0)
    lg.table(["Moved m"], [row, row], 60.0)
    radii = [p.get_radius() for p in lg.ax.patches if isinstance(p, Circle)]
    cap = furniture.TABLE_TOKEN * furniture.ROW * c.theme.size / 2
    assert radii == pytest.approx([5.0, 5.0, cap, cap]) and 5.0 < cap < furniture.ROW * (
        c.theme.size) / 2


@requires_data
def test_a_moved_frame_is_drawn_as_not_real_with_where_each_player_really_was(figure):
    """At 28163 of 1996435, Pierias moved 9 m and Barnett 3 m (`whatif.move`), under the block.
    The figure takes the frame itself and its legend the column, which ends on MOVED: the dashed
    edge's key, the dot's, and each one's metres, the furthest first. Each moved token is edged
    in dashes where he was put, and a dot on his real spot is joined to him by a dashed line,
    unless `origins` is False. `distances=False` leaves the metres out, `notes` adds its lines
    over the group, the real frame draws none of it, and a frame of another match is refused."""
    from dataclasses import replace

    from matplotlib.patches import Circle

    from trackviz import layers, whatif
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    block, keys = [layers.get("block")], canvas.MOVED_KEYS
    put = {51005: (-32.5, 3.5), 50949: (-31.0, 11.5)}
    ctx = whatif.move(scene.at(28163), put)

    def drawn(frame, **kw):
        c = canvas.figure(scene, frame, block, **kw)
        figure.append(c)
        return c, [x.get_text() for x in c.legend.ax.texts]

    def starts(c):
        return {tuple(np.round(ln.get_xydata()[0], 3)): ln.get_linestyle() for ln in c.ax.lines}

    c, texts = drawn(ctx)
    assert c.legend.flow == "down"
    assert texts[texts.index(canvas.MOVED):] == [canvas.MOVED, keys["token"], keys["origin"],
                                                 keys["metres"]]
    assert [x.text for x in c.legend.cells] == ["9.0", "3.0"]
    edges = [p.center for p in c.ax.patches if isinstance(p, Circle) and not p.get_fill()
             and p.get_linestyle() == Theme.linestyle("moved")]
    assert sorted(edges) == sorted(put.values())
    bare, unmarked = drawn(ctx, origins=False)
    real = scene.at(28163).players.set_index("player_id")[["x", "y"]]
    spots = {tuple(np.round(real.loc[p].to_numpy(float), 3)) for p in put}
    assert set(starts(c)) - set(starts(bare)) == spots
    assert all(starts(c)[s] == "--" for s in spots)
    assert len(c.ax.collections) - len(bare.ax.collections) == 2
    assert keys["origin"] not in unmarked and keys["token"] in unmarked
    listless, unlisted = drawn(ctx, distances=False)
    assert not listless.legend.cells and keys["metres"] not in unlisted
    _, noted = drawn(ctx, notes={"Dangerous space": [("Real frame", "8.0 m²")]})
    assert noted.index("Dangerous space") < noted.index(canvas.MOVED)
    assert noted[noted.index("Dangerous space") + 1:][:2] == ["Real frame", "8.0 m²"]
    plain, untouched = drawn(28163)
    assert canvas.MOVED not in untouched and canvas.NOT_OFFERED not in untouched
    assert not plain.legend.cells
    other = replace(ctx, match=replace(ctx.match, match_id=1))
    with pytest.raises(ValueError, match="match 1's"):
        canvas.figure(scene, other, block)


@requires_data
def test_a_moved_frame_leaves_out_what_it_does_not_offer_and_says_so(figure):
    """The same moved frame under the passing options and the runs. The runs do not recompute:
    they leave the pitch, the title and the caption, and the figure draws as the options' alone
    does. The options' title names no threat and the caption credits no xThreat or xPass, which
    the real frame's does. The legend lists under NOT_OFFERED the provider's
    two values and the runs, in the words `what` gives them, over MOVED. With no layer left the
    figure still draws, titled by the one asked for."""
    pytest.importorskip("accessible_space")
    from trackviz import layers, whatif
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = whatif.move(scene.at(28163), {51005: (-32.5, 3.5), 50949: (-31.0, 11.5)})
    options, runs = layers.get("passing_options"), layers.get("runs")
    assert layers.run(runs, scene.at(28163)) and not layers.run(runs, ctx)

    def drawn(lays, **kw):
        c = canvas.figure(scene, ctx, lays, **kw)
        figure.append(c)
        return c, [x.get_text() for x in c.legend.ax.texts], " ".join(
            x.get_text() for x in c.fig.texts).split()

    c, texts, page = drawn([options, runs], what={"runs": "Off-ball runs"})
    alone, _, _ = drawn([options])
    lacks = texts[texts.index(canvas.NOT_OFFERED) + 1:texts.index(canvas.MOVED)]
    assert lacks == ["xT and xPass by SkillCorner", "Off-ball runs"]
    assert set(options.title(ctx).split()) <= set(page) and "threat" not in page
    real = canvas.figure(scene, 28163, [options])
    figure.append(real)
    credited = " ".join(x.get_text() for x in real.fig.texts).split()
    assert {"xThreat", "xPass"} <= set(credited) and not {"xThreat", "xPass"} & set(page)
    assert set(options.credit_on(ctx).split()) <= set(page)
    assert "Off-ball" in runs.credit().split() and "Off-ball" not in page
    assert (len(c.ax.patches), len(c.ax.lines), len(c.ax.collections)) == (
        len(alone.ax.patches), len(alone.ax.lines), len(alone.ax.collections))
    _, texts, page = drawn([runs])
    assert texts[texts.index(canvas.NOT_OFFERED) + 1] == "Runs"
    assert set(runs.title(ctx).split()) <= set(page) and runs.credit() not in " ".join(page)


@requires_data
def test_a_moved_velocity_is_a_dashed_arrow_and_the_timeline_takes_the_moved_frame_s_value(figure):
    """At 28163 under the pressure per frame, Pierias moved and given 4 m/s along x, and the
    opponent nearest the player on the ball stood 6 m further from him. The pitch gains one
    arrow, an outline with no fill that ends 4 m from Pierias, a second of travel, and the legend
    its key; moved with the velocity he had, neither is drawn. The opponents now arrive later
    (`pressure.on_carrier`), so the curve's point at the frame sits lower than on the real
    frame's figure, and every point before it stays where it was."""
    from matplotlib.patches import Polygon

    from trackviz import layers, pressure, whatif
    from trackviz.scene import Scene
    from trackviz.viz import players, timeline
    scene = Scene.load(1996435)
    real = scene.at(28163)
    p = real.players.set_index("player_id")
    carrier = players.on_the_ball(real)
    away = p[p["team"] != p.loc[carrier, "team"]]
    off = away[["x", "y"]].to_numpy(float) - p.loc[carrier, ["x", "y"]].to_numpy(float)
    near = np.hypot(*off.T).argmin()
    back = away[["x", "y"]].to_numpy(float)[near] + 6.0 * off[near] / np.hypot(*off[near])
    key = canvas.MOVED_KEYS["velocity"]

    def drawn(frame):
        c = canvas.figure(scene, frame, [layers.get("arrival_pressure")])
        figure.append(c)
        curve = next(ln.get_ydata() for ln in c.fig.axes[-1].lines
                     if ln.get_linewidth() == pytest.approx(timeline.CURVE_PT))
        arrows = [a for a in c.ax.patches if isinstance(a, Polygon) and not a.get_fill()]
        return curve, arrows, [x.get_text() for x in c.legend.ax.texts]

    was, none, plain = drawn(28163)
    turned = whatif.move(real, {51005: (-32.5, 3.5, 4.0, 0.0), int(away.index[near]): tuple(back)})
    now, (arrow,), texts = drawn(turned)
    assert not none and not any(x.startswith(key) for x in plain)
    assert any(x.startswith(key) for x in texts)
    assert arrow.get_xy()[3] == pytest.approx((-28.5, 3.5))
    _, still, unkeyed = drawn(whatif.move(real, {51005: (-32.5, 3.5)}))
    assert not still and not any(x.startswith(key) for x in unkeyed)
    assert pressure.on_carrier(turned) > pressure.on_carrier(real) + 0.2
    at = np.flatnonzero(np.isfinite(was))[-1]
    assert now[at] < was[at] and np.allclose(now[:at], was[:at], equal_nan=True)


@requires_data
def test_the_sheet_gives_the_chips():
    from trackviz.io.skillcorner import read_match
    assert canvas.chips(read_match(1996435)) == ("A-League 2024/25", "Round 17",
                                                 "Sydney FC v Adelaide United", "1 Feb 2025")


def test_a_key_s_disc_holds_its_number_and_the_direction_points_as_the_pitch_is_drawn(figure):
    """A key's disc is DISC bodies tall and as wide for a short number, a pill for a long one and
    never wider than a key, its number's ink centred on it, read off the drawn paths; its words
    beside it with no heading. The attacking direction's four chevrons point the way asked, up
    tipped above their bases, and nowhere but right, left, up or down."""
    from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
    lg = _canvas(figure, 105, 68, "x").legend
    lg.disc(lg.theme.colour("runs"), "9", "Shirt number")
    lg.disc(lg.theme.colour("pressure"), "1024", "Presses")
    boxes = [p for p in lg.ax.patches if isinstance(p, FancyBboxPatch)]
    d = furniture.DISC * lg.theme.size
    assert [b.get_height() for b in boxes] == pytest.approx([d, d])
    assert boxes[0].get_width() == pytest.approx(d) and d < boxes[1].get_width() <= lg.key_w
    for box, number in zip(boxes, (p for p in lg.ax.patches if isinstance(p, PathPatch))):
        ink = number.get_path().transformed(number.get_transform() - lg.ax.transData)
        e = ink.get_extents()
        assert ((e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2) == pytest.approx(
            (box.get_x() + box.get_width() / 2, box.get_y() + box.get_height() / 2))
    assert [x.get_text() for x in lg.ax.texts] == ["Shirt number", "Presses"]
    for way, sign in (("up", 1), ("down", -1)):
        key = _canvas(figure, 105, 68, "x").legend
        key.direction(way)
        chevrons = [p.get_xy() for p in key.ax.patches if isinstance(p, Polygon)]
        assert len(chevrons) == 4
        assert all(sign * (c[1, 1] - c[0, 1]) > 0 and sign * (c[1, 1] - c[2, 1]) > 0
                   for c in chevrons)
    with pytest.raises(ValueError, match="points"):
        key.direction("north")
