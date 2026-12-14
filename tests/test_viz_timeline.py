"""viz/timeline.py and pressure.ArrivalPressure: the pressure per frame against the arrival times it
is the minimum of, the strip's spans, and a figure's curve and a preset's marks on it, on 1996435.
"""
import matplotlib
import numpy as np
import pytest

from conftest import requires_data

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


@requires_data
def test_the_pressure_per_frame_is_the_opponents_minimum_arrival_time(scene):
    """At each frame of the possession under way at 28162 the layer gives the least of
    `arrival_times` from the carrier's opponents, with their causal velocities, to his spot,
    worked out here from the cache's rows; with nobody on the ball, at 28183, it gives NaN."""
    from trackviz import events, layers, pressure
    lay = layers.get("arrival_pressure")
    held = scene.events[scene.events.event_type == "player_possession"]
    pp = events.player_possession(events.active(held, 28162))
    for f in range(int(pp.frame_start), int(pp.frame_end) + 1):
        rows = scene.between(f, f)
        me = rows[rows.player_id == int(pp.player_id)].iloc[0]
        opp = rows[rows.team != me.team]
        want = np.nanmin(pressure.arrival_times(opp[["x", "y"]].to_numpy(float),
                                                opp[["vx_causal", "vy_causal"]].to_numpy(float),
                                                me[["x", "y"]].to_numpy(float)))
        (out,) = layers.run(lay, scene.at(f))
        assert out.value == pytest.approx(want, abs=1e-9)
        assert (out.vmax, out.rising, out.unit, out.style) == (pressure.AXIS_S, False, "s",
                                                               "pressure")
    (none,) = layers.run(lay, scene.at(28183))
    assert np.isnan(none.value)


@requires_data
def test_a_window_spans_ten_seconds_before_and_five_after_inside_its_half(scene):
    from trackviz.viz import timeline
    assert timeline.span(scene, 28162, "window") == (28162 - 100, 28162 + 50)
    first, last = timeline.span(scene, 28162, "half")
    half = scene.frames.index[scene.frames.period == scene.frames.loc[28162, "period"]]
    assert (first, last) == (half.min(), half.max())
    start = int(half.min())
    assert timeline.span(scene, start + 20, "window")[0] == start
    with pytest.raises(ValueError, match="spans"):
        timeline.span(scene, 28162, "match")


@requires_data
def test_a_figure_draws_the_curve_on_its_window_and_a_preset_s_marks_on_its_half(scene):
    """The pressure's figure at 28162 takes a strip under the pitch and the column beside it,
    the curve's series over the window, solid to the frame and keyed "So far" and "Next"; a
    preset's figure spans the half, a tick for each of the preset's events in it, and names the
    preset in the legend and the caption."""
    from trackviz import layers, presets
    from trackviz.viz import timeline
    from trackviz.viz.canvas import figure
    c = figure(scene, 28162, [layers.get("arrival_pressure")])
    assert c.strip is not None and c.legend.flow == "down"
    assert {"So far", "Next"} <= {x.get_text() for x in c.legend.ax.texts}
    strip = c.fig.axes[-1]
    first, last = timeline.span(scene, 28162, "window")
    values = timeline.series(scene, layers.get("arrival_pressure"), first, last)
    assert len(values) == last - first + 1 and values.notna().any() and values.isna().any()
    curves = [ln for ln in strip.lines if ln.get_linewidth() == pytest.approx(timeline.CURVE_PT)]
    so_far = int(values[values.index <= 28162].notna().sum())
    assert len(curves) == 2 and np.isfinite(curves[0].get_ydata()).sum() == so_far
    p = presets.get("drawing_pressure")
    half = timeline.span(scene, 28162, "half")
    starts = scene.events.set_index("event_id").loc[p.select(scene.events), "frame_start"]
    inside = int(starts.between(*half).sum())
    shown = figure(scene, 28162, [layers.get("possession")], preset=p)
    ticks = [ln for ln in shown.fig.axes[-1].lines if ln.get_linewidth() == pytest.approx(1.0)]
    assert inside >= 1 and len(ticks) == inside
    words = " ".join(x.get_text() for x in shown.fig.texts)
    assert set(p.credit().split()) <= set(words.split())
    assert p.words in {x.get_text() for x in shown.legend.ax.texts}
    with pytest.raises(ValueError, match="timeline"):
        figure(scene, 28162, [layers.get("possession")], timeline="match")


@requires_data
def test_a_curve_is_keyed_only_where_it_is_drawn_and_a_preset_s_ticks_where_they_fall(scene):
    """With no strip, or over the half where no curve is drawn, the pressure's "So far" and
    "Next" are not keyed; over the window round a possession that drew pressure the preset's
    tick falls in it and is keyed under "On the timeline"."""
    from trackviz import layers, presets
    from trackviz.viz.canvas import figure
    lay = layers.get("arrival_pressure")
    for span in (None, "half"):
        c = figure(scene, 28162, [lay, layers.get("possession")], timeline=span)
        assert not {"So far", "Next"} & {x.get_text() for x in c.legend.ax.texts}
        assert (c.strip is None) == (span is None)
    p = presets.get("drawing_pressure")
    start = int(scene.events.set_index("event_id").loc[p.select(scene.events)[0], "frame_start"])
    c = figure(scene, start, [lay], preset=p)
    texts = {x.get_text() for x in c.legend.ax.texts}
    assert {"So far", "On the timeline", p.words} <= texts


@requires_data
def test_a_moment_between_two_frames_draws_the_rule_and_the_dot_between_them(scene):
    """A video's moment a third of the way from 28162 to 28163, inside the possession the first
    test reads, on a span of its own: the rule stands a third of the way between the two frames'
    places, the dot on it and the solid curve ending there. A span that does not hold the frame
    fails, and on 28183, with nobody on the ball, the carrier's ring is keyed only when asked to
    be on any frame ("always"), as a video keeps one legend."""
    from trackviz import layers
    from trackviz.viz import timeline, video
    from trackviz.viz.canvas import ON_THE_BALL, figure
    lay, first, last = layers.get("arrival_pressure"), 28100, 28200
    c = figure(scene, video.between(scene.at(28162), scene.at(28163), 1 / 3), [lay],
               timeline=(first, last))
    strip = c.fig.axes[-1]
    x = (28162 + 1 / 3 - first) / (last - first) * c.strip[2] * 72
    (rule,) = [ln for ln in strip.lines if ln.get_zorder() == 6]
    assert rule.get_xdata()[0] == pytest.approx(x)
    (dot,) = [s for s in strip.collections if s.get_zorder() == 7]
    assert dot.get_offsets()[0][0] == pytest.approx(x)
    solid = [ln for ln in strip.lines if ln.get_linewidth() == pytest.approx(timeline.CURVE_PT)
             and ln.get_alpha() == 1.0][0]
    xs, ys = solid.get_xdata(), np.asarray(solid.get_ydata(), float)
    assert xs[np.isfinite(ys)].max() == pytest.approx(x)
    with pytest.raises(ValueError, match="own span"):
        timeline.span(scene, 28162, (28170, 28200))

    def keyed(carrier):
        c = figure(scene, 28183, [lay], carrier=carrier, timeline=(first, last))
        return ON_THE_BALL in {t.get_text() for t in c.legend.ax.texts}
    assert not keyed(True) and keyed("always")


@requires_data
def test_the_strip_lines_up_on_the_pitch_under_the_narrowest_header(scene):
    """The pressure's figure under a long title of one's own, with the sheet's three chips and the
    score bug, read off the rendered pixels at 100 dpi: the title, the caption and the strip's ink
    all start on the pitch's left goal line and the strip stays inside the right one, within two
    pixels; the pitch keeps MIN_PITCH of the height."""
    from trackviz import layers, style
    from trackviz.viz import Theme, canvas
    t = Theme(dpi=100)
    own = "Attackers in an offside position and the line that sets it at the pass"
    c = canvas.figure(scene, 28162, [layers.get("arrival_pressure")], theme=t, title=own)
    c.fig.set_dpi(100)
    with c.theme:
        c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(int)
    ink = np.abs(img - np.array(style.srgb([t.palette.stage])[0] * 255)).max(axis=2) > 24
    h = ink.shape[0]
    left, bottom, right, top = (v * 100 for v in c.edges)
    x, y, w, sh = (v * 100 for v in c.strip)
    assert c.edges[3] - c.edges[1] >= canvas.MIN_PITCH * c.fig.get_figheight()
    strip = ink[int(h - y - sh) + 1:int(h - y) - 1, :int(c.edges[2] * 100) + 10]
    cols = np.flatnonzero(strip.any(0))
    assert abs(cols[0] - left) <= 2 and cols[-1] <= right + 2
    assert abs(np.flatnonzero(ink[:int(h - top - 5)].any(0))[0] - left) <= 2
    foot = ink[int(h - y) + 2:]
    assert abs(np.flatnonzero(foot.any(0))[0] - left) <= 2
