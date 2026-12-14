"""viz/paths.py: a path drawn as the viewer's comet, read off the rendered pixels and the drawn
paths, never off the numbers that place it: its opacity and width from tail to token edge, the
arrow's tip, the faded comet ahead with its round end, the dashes of what is not real, and a layer
from another package drawn as it returns."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from test_layers import _install_plugin  # noqa: E402
from trackviz import layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.viz import Theme, canvas, paths  # noqa: E402
from trackviz.viz.players import TOKEN_M  # noqa: E402

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})
DPI = 400
# where the test's player stands at the frame drawn, clear of every pitch marking
X0, Y0 = -20.0, 25.0


def _ctx(now=20):
    return layers.Context(MATCH, pd.Series({"frame_id": now}), pd.DataFrame())


def _run(last=20, vx=5.0, **kw):
    """Player 1 at 5 m/s along y = Y0, from 10 m short of X0 at frame 0 to X0 at frame 20, the
    frame drawn, on to frame `last`, with velocity `vx` at frame 20. Tests read x from X0."""
    f = np.arange(last + 1)
    pts = pd.DataFrame({"player_id": 1, "frame_id": f, "x": X0 - 10 + 0.5 * f, "y": Y0,
                        "vx": np.where(f == 20, vx, np.nan), "vy": np.where(f == 20, 0.0, np.nan)})
    return layers.Paths(points=pts, **({"style": "options"} | kw))


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []

    def make(**kw):
        c = canvas.canvas(105, 68, "x", legend=False, theme=Theme(dpi=DPI), **kw)
        c.fig.set_dpi(DPI)
        made.append(c)
        return c

    yield make
    for c in made:
        plt.close(c.fig)


def _alpha(c, colour, xs, ys=(0.0,), surface=None, at=(X0, Y0)):
    """The opacity each pixel at (x, y) from `at` shows of `colour` over the surface, on the
    channel where the two differ most."""
    c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(float)
    bg = style.srgb([surface or c.theme.palette.stage])[0] * 255
    fg = style.srgb([colour])[0] * 255
    k = int(np.argmax(np.abs(fg - bg)))
    px = c.ax.transData.transform(np.array([(at[0] + x, at[1] + y) for x in xs for y in ys]))
    h = img.shape[0]
    got = np.array([img[int(h - py), int(px_)][k] for px_, py in px])
    return ((got - bg[k]) / (fg[k] - bg[k])).reshape(len(xs), len(ys))


def _profile(x, cut, alphas=style.COMET_ALPHA, tail=-10.0):
    frac = np.clip((np.asarray(x) - tail) / (cut - tail), 0, 1)
    return alphas[0] + (alphas[1] - alphas[0]) * frac


def test_a_comet_runs_from_its_tail_to_the_token_s_edge_at_the_viewer_s_opacities(figure):
    """Read on the centre line's pixels: the profile is full where the path meets the token's
    edge, 1.3 m short of the player, and held full under it; with no token it runs to the centre.
    Within 0.02: at the standard figure's 33 pixels per metre the pixels within 0.1 m of the
    token's edge read up to 0.016 under the profile, a level of 8 bits more than the rest."""
    colour = style.palette()["options"]
    c = figure()
    paths.draw(c.ax, _run(), _ctx(), theme=c.theme)
    xs = [-8.0, -5.0, -1.35, -0.5]
    got = _alpha(c, colour, xs)[:, 0]
    assert got == pytest.approx(_profile(xs, -TOKEN_M / 2), abs=0.02)
    c0 = figure()
    paths.draw(c0.ax, _run(), _ctx(), theme=c0.theme, token=0)
    assert _alpha(c0, colour, xs)[:, 0] == pytest.approx(_profile(xs, 0.0), abs=0.02)


def test_a_comet_widens_as_the_viewer_s_and_has_no_seams(figure):
    """The width is the sum of the opacity across a column over the centre's, in metres; across
    the comet the opacity does not vary."""
    colour = style.palette()["options"]
    c = figure()
    paths.draw(c.ax, _run(), _ctx(), theme=c.theme)
    per_px = paths.pixels_per_unit(c.ax, DPI) / paths.OVERSAMPLE
    ys = np.arange(-0.4, 0.4, 1 / per_px)
    for x in (-8.0, -3.0):
        col = _alpha(c, colour, [x], ys)[0]
        frac = (x + 10) / (10 - TOKEN_M / 2)
        width = style.COMET_M[0] + (style.COMET_M[1] - style.COMET_M[0]) * frac
        assert col.sum() / col.max() / per_px == pytest.approx(width, abs=0.02)
    core = _alpha(c, colour, [-3.0], np.linspace(-0.08, 0.08, 9))[0]
    assert np.ptp(core) < 0.01


def test_the_arrow_ends_where_one_second_at_its_velocity_takes_the_player(figure):
    """Read on the drawn polygon, in metres; under the token's radius there is no arrow."""
    c = figure()
    arts = paths.draw(c.ax, _run(vx=5.0), _ctx(), theme=c.theme)
    (arrow,) = [a for a in arts if hasattr(a, "get_xy")]
    xy = arrow.get_path().transformed(arrow.get_transform() - c.ax.transData).vertices
    assert xy[:, 0].max() - X0 == pytest.approx(5.0 * paths.ARROW_S) and xy[:, 0].min() == X0
    slow = paths.draw(c.ax, _run(vx=1.0), _ctx(), theme=c.theme)
    assert not any(hasattr(a, "get_xy") for a in slow)


def test_what_came_next_is_faded_from_the_token_s_edge_to_a_round_end(figure):
    colour = style.palette()["options"]
    c = figure()
    paths.draw(c.ax, _run(last=30, vx=np.nan), _ctx(), theme=c.theme, token=0)
    lo, hi = style.AHEAD_ALPHA
    got = _alpha(c, colour, [0.2, 2.5, 4.9])[:, 0]
    assert got == pytest.approx(lo + (hi - lo) * np.array([0.04, 0.5, 0.98]), abs=0.015)
    beyond = _alpha(c, colour, [5.0 + 0.6 * style.COMET_M[1] / 2])[0, 0]
    assert beyond == pytest.approx(hi, abs=0.015)


def test_a_bold_path_and_its_arrow_are_bold_times_as_wide_and_what_came_next_stronger(figure):
    """Read as the tests above read a path: the width summed across a column, the arrow's shaft
    off its polygon, and the faded comet's opacity on its centre line."""
    colour = style.palette()["options"]
    c = figure()
    arts = paths.draw(c.ax, _run(bold=True), _ctx(), theme=c.theme)
    per_px = paths.pixels_per_unit(c.ax, DPI) / paths.OVERSAMPLE
    ys = np.arange(-0.6, 0.6, 1 / per_px)
    for x in (-8.0, -3.0):
        col = _alpha(c, colour, [x], ys)[0]
        frac = (x + 10) / (10 - TOKEN_M / 2)
        width = style.COMET_M[0] + (style.COMET_M[1] - style.COMET_M[0]) * frac
        assert col.sum() / col.max() / per_px == pytest.approx(style.BOLD * width, abs=0.02)
    (arrow,) = [a for a in arts if hasattr(a, "get_xy")]
    xy = arrow.get_path().transformed(arrow.get_transform() - c.ax.transData).vertices
    assert xy[0, 1] - xy[6, 1] == pytest.approx(style.BOLD * paths.ARROW_M[0])
    ahead = figure()
    paths.draw(ahead.ax, _run(last=30, vx=np.nan, bold=True), _ctx(), theme=ahead.theme, token=0)
    lo, hi = style.BOLD_AHEAD_ALPHA
    got = _alpha(ahead, colour, [0.2, 2.5, 4.9])[:, 0]
    assert got == pytest.approx(lo + (hi - lo) * np.array([0.04, 0.5, 0.98]), abs=0.015)


def test_a_path_s_strength_scales_every_opacity_it_is_drawn_at(figure):
    """Read on the centre line's pixels, before the frame and after it, and on the arrow's face: a
    path whose points carry a strength of 0.4 shows 0.4 of each opacity a path at full strength
    shows; a strength out of [0, 1], or two on one path, is refused when the output is built."""
    def faded(run, s=0.4):
        return layers.Paths(points=run.points.assign(strength=s), style=run.style)

    colour = style.palette()["options"]
    c = figure()
    paths.draw(c.ax, faded(_run(last=30, vx=np.nan)), _ctx(), theme=c.theme, token=0)
    before = _alpha(c, colour, [-8.0, -5.0])[:, 0]
    assert before == pytest.approx(0.4 * _profile([-8.0, -5.0], 0.0), abs=0.01)
    lo, hi = style.AHEAD_ALPHA
    after = _alpha(c, colour, [2.5, 4.9])[:, 0]
    assert after == pytest.approx(0.4 * (lo + (hi - lo) * np.array([0.5, 0.98])), abs=0.01)
    arts = paths.draw(figure().ax, faded(_run()), _ctx(), theme=c.theme)
    (arrow,) = [a for a in arts if hasattr(a, "get_xy")]
    assert arrow.get_facecolor()[3] == pytest.approx(0.4 * style.COMET_ALPHA[1])
    for bad in (-0.1, 1.5, np.nan, np.linspace(0, 1, 21)):
        with pytest.raises(ValueError, match="strength"):
            faded(_run(), bad)


def test_a_trail_that_turns_back_on_its_own_line_is_drawn(figure):
    """A player who turns and walks back the way he came, as one does on frame 28069 of 1996435:
    the sample at the turn sits between two that coincide and has no direction of its own. It
    takes the next sample's, so the outline has no NaN and the comet rises from its tail to the
    turn, read off the pixels."""
    import warnings
    colour = style.palette()["options"]
    run = _run(vx=np.nan)
    x = run.points["x"].to_numpy().copy()
    x[18:] = x[16:13:-1]
    run = layers.Paths(points=run.points.assign(x=x), style="options")
    c = figure()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert paths.draw(c.ax, run, _ctx(), theme=c.theme, token=0)
    tail, near = _alpha(c, colour, [-7.0, -2.5], at=(x[17], Y0))[:, 0]
    assert 0 < tail < near


def test_what_is_not_real_is_dashed(figure):
    """An estimated path is cut into the theme's dashes, 4 on and 3 off in head widths."""
    colour = style.palette()["options"]
    c = figure()
    arts = paths.draw(c.ax, _run(provenance="estimated"), _ctx(), theme=c.theme, token=0)
    xs = np.arange(-9.0, -1.0, 0.05)
    on = _alpha(c, colour, xs)[:, 0] > 0.03
    gaps = np.flatnonzero(np.diff(on.astype(int)) == -1)
    assert len(gaps) >= 3
    on_m, off_m = np.multiply((4, 3), style.COMET_M[1])
    assert np.diff(xs[gaps]) == pytest.approx(on_m + off_m, abs=0.1)
    (arrow,) = [a for a in arts if hasattr(a, "get_xy")]
    assert arrow.get_fill() is False and arrow.get_linestyle() != "-"


def test_the_kit_style_draws_each_path_in_its_shirt_cased_where_it_does_not_read(figure):
    c = figure(turf=True)
    run = _run(style="kit")
    with pytest.raises(ValueError, match="players' colours"):
        paths.draw(c.ax, run, _ctx(), theme=c.theme)
    shirt = "#60afff"
    assert style.casing(shirt, c.theme.palette.turf)
    arts = paths.draw(c.ax, run, _ctx(), pd.DataFrame({"player_id": [1], "shirt": [shirt]}),
                      c.theme, surface="turf")
    images = [a for a in arts if not hasattr(a, "get_xy")]
    assert len(images) == 2
    assert _alpha(c, shirt, [-3.0], surface=c.theme.palette.turf)[0, 0] > 0.5


def test_a_muted_theme_draws_the_shirt_halfway_to_the_stage_without_its_underlay(figure):
    """A secondary layer's path: its comet in the shirt `Palette.tone` moves halfway to the
    stage, and no underlay where the full theme lays one on the turf."""
    c = figure(turf=True)
    shirt = "#60afff"
    m = c.theme.muted()
    arts = paths.draw(c.ax, _run(style="kit", vx=np.nan), _ctx(),
                      pd.DataFrame({"player_id": [1], "shirt": [shirt]}), m, surface="turf")
    (comet,) = [a for a in arts if not hasattr(a, "get_xy")]
    rgb = np.asarray(comet.get_array())[0, 0, :3]
    assert tuple(rgb) == pytest.approx(tuple(style.srgb([m.palette.tone(shirt)])[0]))


def test_a_layer_from_another_package_draws_as_the_paths_it_returns(tmp_path, monkeypatch,
                                                                    figure):
    """No line of trackviz knows the toy: it returns Paths and is drawn as Paths."""
    _install_plugin(tmp_path, "toyplugin_paths", "toy_paths", body="""
            def compute(self, ctx):
                import pandas as pd
                return layers.Paths(points=pd.DataFrame({
                    "player_id": 1, "frame_id": [0, 1, 2], "x": [-6.0, -3.0, -0.5],
                    "y": 0.0}), style="vision")
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    (out,) = layers.run(layers.get("toy_paths"), _ctx(now=2))
    c = figure()
    assert paths.draw(c.ax, out, _ctx(now=2), theme=c.theme)
    assert _alpha(c, c.theme.colour("vision"), [-2.0], at=(0.0, 0.0))[0, 0] > 0.5


def _two(path: bool | str = False) -> layers.Paths:
    """Player 1 along y = 0 and player 2 along y = 10, both over frames 0 to 30 at 0.5 m a frame;
    `path` True names one path a player, his id, and "split" gives player 1 a second path over
    the same frames along y = 20, named apart from his first."""
    f = np.arange(31)
    pts = pd.DataFrame({"player_id": np.repeat([1, 2], 31), "frame_id": np.tile(f, 2),
                        "x": np.tile(-25 + 0.5 * f, 2), "y": np.repeat([0.0, 10.0], 31)})
    if path == "split":
        second = pts[pts["player_id"] == 1].assign(y=20.0, path="b")
        pts = pd.concat([pts.assign(path="a").iloc[:31], second, pts.assign(path="a").iloc[31:]],
                        ignore_index=True)
    elif path:
        pts["path"] = pts["player_id"]
    return layers.Paths(points=pts, style="options")


def test_a_player_s_paths_draw_apart_where_named_and_as_one_where_not_in_every_renderer(figure):
    """Several paths of one player in one output, a player's runs over a match say, are each
    drawn as a path of their own where the points name them (`Paths.keys`), in the figure, the
    video and the 3D page's export; one path per player, named by his id, draws exactly what no
    column draws, read off the comets' images, the video's carried points and the export's
    payload, so the layers that name no path draw as before."""
    from trackviz.viewer import layers as on_turf
    from trackviz.viz import video

    class Toy(layers.Layer):
        name, citation, licence, verdict, provenance, recomputes = (
            "toy_two", "x", "MIT", "IMPLEMENT", "derived", True)

        def __init__(self, out: layers.Paths) -> None:
            self.out = out

        def compute(self, ctx: layers.Context) -> layers.Paths:
            return self.out

    def comets(out):
        c = figure()
        arts = paths.draw(c.ax, out, _ctx(now=30), theme=c.theme, token=0)
        return [np.asarray(a.get_array()) for a in arts if not hasattr(a, "get_xy")]

    def carried(out):
        p = video.tween(out, out, 0.5, (20, 21)).points
        return p.drop(columns="path", errors="ignore").sort_values(
            ["player_id", "y", "frame_id"], ignore_index=True)

    def exported(out):
        rows, _ = on_turf.export([_ctx(now=20)], [Toy(out)], [1, 2], {})
        return rows[0]["outputs"][0]["frames"][0]

    plain, named, split = _two(), _two(True), _two("split")
    assert len(comets(plain)) == len(comets(named)) == 2
    assert all(np.array_equal(a, b) for a, b in zip(comets(plain), comets(named)))
    pd.testing.assert_frame_equal(carried(plain), carried(named), check_exact=True)
    assert exported(plain) == exported(named)
    assert len(comets(split)) == 3
    assert [p[0] for p in exported(split)] == [0, 0, 1]
    # each of player 1's two paths keeps its own head, carried along its own line
    moved = video.tween(split, split, 0.5, (20, 21)).points
    heads = moved[(moved["player_id"] == 1) & (moved["frame_id"] == 20)].sort_values("y")
    assert heads["y"].tolist() == [0.0, 20.0]
    assert heads["x"].tolist() == [-25 + 0.5 * 20.5] * 2
    with pytest.raises(ValueError, match="missing"):
        layers.Paths(points=split.points.assign(path=None))


def test_a_comet_searched_near_its_path_draws_the_pixels_a_search_of_its_whole_box_draws(
        monkeypatch):
    """The pixels more than REACH_PX past a comet's widest point are not searched for their
    nearest point of the path, since the outline clips them away: a long diagonal comet, bold, at
    the standard dpi, with what came next and on the turf, draws the same pixels as with the search
    reaching every pixel of its box."""
    import matplotlib.pyplot as plt

    from trackviz.viz import video
    f = np.arange(61)
    run = layers.Paths(points=pd.DataFrame({
        "player_id": 1, "frame_id": f, "x": -40 + 1.2 * f, "y": -25 + 0.8 * f + 3 * np.sin(f / 9)}),
        style="runs", bold=True)

    def drawn():
        c = canvas.canvas(105, 68, "x", legend=False, turf=True)
        try:
            paths.draw(c.ax, run, _ctx(now=40), theme=c.theme, surface="turf")
            return video.pixels(c)
        finally:
            plt.close(c.fig)

    bounded = drawn()
    monkeypatch.setattr(paths, "REACH_PX", np.inf)
    assert np.array_equal(bounded, drawn())
