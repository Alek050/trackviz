"""viz/video.py: the video's frames over the tracked ones, the players and every output type carried
between two frames for display only, a top the layer sets per frame held for the clip; and on the
data, a tracked frame of the video drawn as its figure pixel for pixel, no model run on a frame in
between, a choice of whom to draw for kept on every frame between, the frames drawn in two
processes the same as in one, the mp4 read back with ffprobe, and an annealing's search played
step by step."""
import shutil
from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from conftest import requires_data  # noqa: E402
from trackviz import layers  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.layers import Mark, Marks, Paths, PerFrame, PerPair, PerPlayer, Surface  # noqa: E402
from trackviz.viz import canvas, video  # noqa: E402

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})
FIRST, LAST = 28150, 28152            # three tracked frames of 1996435, a carrier on none of them
CORE = ("movement", "arrival_pressure")


def _ctx(frame_id, xs, ball=0.0, ids=(1, 2)):
    players = pd.DataFrame({"player_id": list(ids), "team": "home", "x": np.asarray(xs, float),
                            "y": 0.0, "vx": 1.0, "vy": 0.0, "frame_id": frame_id})
    frame = pd.Series({"frame_id": frame_id, "ball_x": ball, "ball_y": 0.0, "ball_z": 0.0},
                      dtype=object)
    return layers.Context(MATCH, frame, players, pd.DataFrame({"event_id": [str(frame_id)]}))


def test_the_video_runs_its_frames_between_the_tracked_ones_and_holds_a_gap():
    assert video._ticks(np.array([10, 11, 12]), 3) == (
        (0, 1, 0.0), (0, 1, 1 / 3), (0, 1, 2 / 3), (1, 2, 0.0), (1, 2, 1 / 3), (1, 2, 2 / 3),
        (2, 2, 0.0))
    assert video._ticks(np.array([10, 12]), 3) == ((0, 0, 0.0),) * 6 + ((1, 1, 0.0),)
    assert video._factor(30) == 3 and video._factor(10) == 1
    for fps in (25, 5):
        with pytest.raises(ValueError, match="whole multiple"):
            video._factor(fps)


def test_between_puts_each_player_and_the_ball_on_the_line_from_one_frame_to_the_next():
    """Player 1 from 0 to 3 m, player 2 on the first frame alone, player 3 on the second alone:
    a third of the way, 1 m, 2 where the first frame has him, 3 not drawn; the ball on its line,
    the frame's id a third of the way, and the events the first frame's."""
    a, b = _ctx(100, [0.0, 5.0]), _ctx(101, [3.0, 9.0], ball=3.0, ids=(1, 3))
    m = video.between(a, b, 1 / 3)
    assert m.players.set_index("player_id")["x"].to_dict() == pytest.approx({1: 1.0, 2: 5.0})
    assert m.frame["ball_x"] == pytest.approx(1.0)
    assert m.frame["frame_id"] == pytest.approx(100 + 1 / 3)
    assert int(m.frame["frame_id"]) == 100 and m.events is a.events
    assert a.players["x"].tolist() == [0.0, 5.0]           # the frames themselves untouched
    # a ball the tracking lost, pandas' NA as a frame row holds it: lost on the next frame it
    # stays where the first has it, as a player does, and lost on the first it is not drawn
    lost = replace(b, frame=pd.Series({**b.frame.to_dict(), "ball_x": pd.NA}, dtype=object))
    assert video.between(a, lost, 0.5).frame["ball_x"] == 0.0
    assert np.isnan(video.between(lost, a, 0.5).frame["ball_x"])


def test_tween_carries_each_output_type_to_its_counterpart_on_the_next_frame():
    """By output type, half way: a field's cells on the same grid, a number per player and per
    pair where both frames have it, a value per frame, the points of marks alike; a boolean, a
    pair on one frame alone, marks that differ, a field on another grid, stay as the first."""
    x, y = np.arange(3.0), np.arange(2.0)
    f1 = Surface(x=x, y=y, values=np.zeros((2, 3)))
    f2 = Surface(x=x, y=y, values=np.ones((2, 3)))
    assert video.tween(f1, f2, 0.5).values == pytest.approx(np.full((2, 3), 0.5))
    assert video.tween(f1, Surface(x=x + 1, y=y, values=np.ones((2, 3))), 0.5) is f1
    assert video.tween(f1, f2, 0.0) is f1
    n1, n2 = (PerPlayer(values=pd.Series(v, index=[1, 2])) for v in ([0.0, 2.0], [1.0, np.nan]))
    assert video.tween(n1, n2, 0.5).values.tolist() == [0.5, 2.0]
    yes = PerPlayer(values=pd.Series([True, False], index=[1, 2]))
    assert video.tween(yes, PerPlayer(values=pd.Series([False, True], index=[1, 2])), 0.5) is yes
    p1 = PerPair(pairs=pd.DataFrame({"from_id": [1, 1], "to_id": [2, 3], "value": [0.2, 0.4]}))
    p2 = PerPair(pairs=pd.DataFrame({"from_id": [1], "to_id": [2], "value": [0.6]}))
    assert video.tween(p1, p2, 0.5).pairs["value"].tolist() == pytest.approx([0.4, 0.4])
    assert video.tween(PerFrame(value=1.0), PerFrame(value=3.0), 0.25).value == 1.5
    line = Marks(marks=(Mark("line", np.array([[0.0, 0.0], [0.0, 10.0]])),))
    moved = Marks(marks=(Mark("line", np.array([[4.0, 0.0], [4.0, 10.0]])),))
    assert video.tween(line, moved, 0.5).marks[0].xy[:, 0].tolist() == [2.0, 2.0]
    assert video.tween(line, Marks(marks=moved.marks * 2), 0.5) is line


def test_marks_are_carried_only_where_each_is_the_same_mark_on_the_next_frame():
    """Two squares a little further on, each in its place and order, are carried; the same two
    listed the other way round, as Voronoi cells come in no fixed order, a square whose ring starts
    a corner on, and a line read backwards are held, not morphed into one another."""
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    a = Marks(marks=(Mark("polygon", sq), Mark("polygon", sq + 10)))
    on = Marks(marks=(Mark("polygon", sq + 0.2), Mark("polygon", sq + 10.2)))
    assert video.tween(a, on, 0.5).marks[0].xy[0].tolist() == pytest.approx([0.1, 0.1])
    assert video.tween(a, Marks(marks=on.marks[::-1]), 0.5) is a
    turned = Marks(marks=(Mark("polygon", np.roll(sq + 0.2, 1, axis=0)), on.marks[1]))
    assert video.tween(a, turned, 0.5) is a
    line = Marks(marks=(Mark("line", np.array([[0.0, 0.0], [10.0, 0.0]])),))
    back = Marks(marks=(Mark("line", np.array([[10.0, 0.0], [0.0, 0.0]])),))
    assert video.tween(line, back, 0.5) is line
    assert video.follows(a.marks, on.marks) and not video.follows(line.marks, back.marks)


def test_a_path_s_head_runs_from_its_point_on_one_frame_to_its_point_on_the_next():
    """A trail into frame 5 and the next into frame 6, a metre a frame: half way, the trail into
    frame 5 with its head at 5.5 m, its arrow's velocity half way too; what came next carried only
    where the first frame's path draws it."""
    def trail(now, ahead=0):
        f = np.arange(now - 3, now + ahead + 1)
        return Paths(points=pd.DataFrame({"player_id": 1, "frame_id": f, "x": f.astype(float),
                                          "y": 0.0, "vx": np.where(f == now, float(now), np.nan),
                                          "vy": np.where(f == now, 0.0, np.nan)}))
    p = video.tween(trail(5), trail(6), 0.5, (5, 6)).points
    assert p["frame_id"].tolist() == [2, 3, 4, 5] and p["x"].tolist() == [2.0, 3.0, 4.0, 5.5]
    assert p["vx"].iloc[-1] == pytest.approx(5.5)
    q = video.tween(trail(5, ahead=2), trail(6, ahead=2), 0.5, (5, 6)).points
    assert q["frame_id"].tolist() == [2, 3, 4, 5, 6, 7, 8]
    first = trail(5)
    assert video.tween(first, trail(6), 0.5) is first      # with no frames to read the heads at
    # a path's one strength, 0.2 on one frame and 0.6 on the next, is 0.4 on all its points
    faded = [Paths(points=t.points.assign(strength=s)) for t, s in ((trail(5, 2), 0.2),
                                                                      (trail(6, 2), 0.6))]
    strength = video.tween(*faded, 0.5, (5, 6)).points["strength"]
    assert strength.nunique() == 1 and strength.iloc[0] == pytest.approx(0.4)


def test_a_top_the_layer_sets_frame_by_frame_is_held_at_the_clip_s_largest():
    """A field drawn to its own top on each frame and a number's ring to the largest on each take
    the largest of the clip, so a value keeps its colour and its width; a share keeps its 1."""
    x, y = np.arange(3.0), np.arange(2.0)

    def key(top, most):
        outs = (Surface(x=x, y=y, values=np.zeros((2, 3)), vmax=top),
                PerPlayer(values=pd.Series([most / 2, most], index=[1, 2])),
                Surface(x=x, y=y, values=np.zeros((2, 3)), heading="share"))
        return video.Key(_ctx(0, [0.0, 1.0]), (outs,), ((),))
    held = video.held([key(0.1, 2.0), key(0.3, 4.0)])
    for k in held:
        field, ring, share = k.outputs[0]
        assert (field.vmax, ring.vmax, share.vmax) == (0.3, 4.0, None)


def test_smoothing_leaves_a_steady_field_as_it_is_and_a_gap_unfilled():
    """A field that does not change is not changed; a cell missing on a frame keeps every frame
    whose window holds it as it was; the window is odd and 5 or more."""
    steady = np.full((12, 2, 3), 0.3)
    assert video.smooth(steady, 5) == pytest.approx(steady)
    v = np.random.default_rng(0).random((12, 2, 3))
    v[6, 0, 0] = np.nan
    s = video.smooth(v, 5)
    assert np.array_equal(s[4:9, 0, 0], v[4:9, 0, 0], equal_nan=True)
    assert not np.allclose(s[:, 1, 1], v[:, 1, 1])
    assert np.nanmin(v) <= np.nanmin(s) <= np.nanmax(s) <= np.nanmax(v)
    assert np.array_equal(s[:2], v[:2], equal_nan=True)     # a window that runs off the frames
    for window in (3, 6):
        with pytest.raises(ValueError, match="odd number"):
            video.smooth(v, window)


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


@requires_data
def test_a_tracked_frame_of_the_video_is_its_figure_pixel_for_pixel(scene):
    """Every frame of the video that falls on a tracked frame is `canvas.figure` of that frame,
    on the whole scene, with the clip's size, legend, title, caption and timeline: not one pixel
    apart. A passage of one frame is its figure, and its caption says the frames between are
    interpolated only when asked and only where something is."""
    import matplotlib.pyplot as plt
    lays = [layers.get(n) for n in CORE] + [layers.get("vision", player=28293)]
    assert "interpolated" not in video.passage(scene, FIRST, LAST, lays[:1]).figure["caption"]
    clip = video.passage(scene, FIRST, LAST, lays, note=True)
    drawn = list(video.frames(clip))
    assert len(drawn) == 7 and clip.figure["caption"].endswith(
        video.NOTES["passage"].format(fps=30, source=10.0))
    for k, (i, _, u) in enumerate(clip.ticks):
        if u:
            continue
        c = canvas.figure(scene, FIRST + i, lays, **clip.figure)
        assert np.array_equal(video.pixels(c), drawn[k]), FIRST + i
        plt.close(c.fig)
    one = video.passage(scene, FIRST, FIRST, lays[:1], fps=10, note=True)
    (frame,) = video.frames(one)
    c = canvas.figure(scene, FIRST, lays[:1], **one.figure)
    assert np.array_equal(video.pixels(c), frame) and "interpolated" not in one.figure["caption"]
    plt.close(c.fig)
    # with a preset the layers run on the events it keeps, as the figure runs them
    runs = [layers.get("runs")]
    kept = video.passage(scene, 57341, 57341, runs, fps=10, preset="channel_runs")
    (frame,) = video.frames(kept)
    c = canvas.figure(scene, 57341, runs, **kept.figure)
    assert np.array_equal(video.pixels(c), frame)
    plt.close(c.fig)


@requires_data
def test_a_clip_settles_its_size_on_its_longest_table(scene):
    """The clip settles its size and legend on the frame whose table runs longest, and that frame
    draws in the column the clip settled: from 28130 to 28155, 10 pairs of the marking and then
    12; from 28171 to 28196, 11 and then 14 at 28182, a table no column holds, which lists the
    pairs that fit and how many it leaves out (`canvas.figure`)."""
    marking = [layers.get("marking")]
    for first, last, start, most in ((28130, 28155, 10, 12), (28171, 28196, 11, 14)):
        clip = video.passage(scene, first, last, marking)
        rows = [len(k.outputs[0][0].pairs) for k in clip.keys]
        assert rows[0] == start and max(rows) == most
        longest = rows.index(most)
        (frame,) = video.frames(replace(clip, ticks=((longest, longest, 0.0),)))
        assert frame.shape[:2] == (1080, 1919)


@requires_data
def test_a_clip_is_titled_off_the_first_frame_its_layer_draws_on(scene):
    """No player possession is under way at 25180 or 25185, one is from 25190: a clip from 25180
    to 25205 takes the possession layer's title and caption from the first frame it draws on, not
    the nothing its first frame says."""
    lay = layers.get("possession")
    assert lay.title(scene.at(25180)) == "No player on the ball at this moment"
    clip = video.passage(scene, 25180, 25205, [lay])
    assert clip.figure["title"] == lay.title(scene.at(25190)) == "Pressure and options on the ball"
    assert clip.figure["caption"].startswith(lay.credit())


@requires_data
def test_a_lost_ball_and_a_run_s_changing_strength_draw_between_their_frames(scene):
    """The tracking loses the ball between 2689 and 2690, and a run at full strength on its
    passing moment, 137, is 0.4 on the frames either side: both draw on every frame between."""
    assert np.isnan(scene.frames.loc[2690, "ball_x"]) and scene.passing_moment("1_0") == 137
    for first, last, lay in ((2689, 2690, layers.get("movement")),
                             (136, 138, layers.get("runs", moment=True))):
        clip = video.passage(scene, first, last, [lay])
        assert len(list(video.frames(clip))) == len(clip.ticks)
    with pytest.raises(ValueError, match="odd number"):
        video.passage(scene, FIRST, LAST, [layers.get("movement")], smooth=4)


@requires_data
def test_no_model_runs_on_a_frame_between_two_tracked_frames(scene):
    """A layer that records every frame it is run on: building the clip runs it once on each
    tracked frame, on the players as tracked, and drawing the video, frames between included,
    runs it on none."""
    seen = []

    class Spy(layers.Layer):
        name, citation, licence, verdict, provenance, recomputes = (
            "spy", "-", "MIT", "IMPLEMENT", "derived", True)

        def compute(self, ctx):
            seen.append((ctx.frame["frame_id"], ctx.players[["player_id", "x", "y"]].copy()))
            return PerFrame(value=float(ctx.players["x"].mean()))
    clip = video.passage(scene, FIRST, LAST, [Spy()])
    assert [f for f, _ in seen] == list(range(FIRST, LAST + 1))
    for f, players in seen:
        assert float(f).is_integer() and int(f) in scene.frames.index
        pd.testing.assert_frame_equal(players, scene.at(int(f)).players[["player_id", "x", "y"]])
    list(video.frames(clip))
    assert len(seen) == LAST - FIRST + 1


@requires_data
def test_a_passage_drawn_for_one_player_draws_him_alone_on_every_frame_between(scene,
                                                                             monkeypatch):
    """`who` goes through `passage` to every frame's figure: the movement drawn for one player
    of FIRST is his path alone on each of the video's seven frames, the four between tracked
    frames included, and each frame's legend says the choice."""
    import matplotlib.pyplot as plt

    from trackviz.viz import paths, who
    pid = int(scene.at(FIRST).players["player_id"].iloc[0])
    clip = video.passage(scene, FIRST, LAST, [layers.get("movement")], who={pid})
    seen = []
    real = paths.draw

    def draw(ax, o, *args, **kwargs):
        seen.append(set(o.points["player_id"]))
        return real(ax, o, *args, **kwargs)
    monkeypatch.setattr(paths, "draw", draw)
    for i, j, u in clip.ticks:
        c = video._draw(clip.scene, clip.layers, clip.series, clip.figure, clip.keys[i],
                        clip.keys[j], u, figure_only=True)
        assert who.DRAWN_FOR in {x.get_text() for x in c.legend.ax.texts}
        plt.close(c.fig)
    assert sum(u > 0 for _, _, u in clip.ticks) == 4 and seen == [{pid}] * len(clip.ticks)


@requires_data
def test_a_layer_drawn_whole_is_drawn_whole_on_every_frame_of_a_passage(scene, monkeypatch):
    """The offside layer declares itself whole (`Layer.whole`), and the clip carries that to every
    frame's figure: from 27783 of 1996435, drawn for one attacker, each of the video's frames hands
    the rings the players it hands them for everyone, him and the others."""
    import matplotlib.pyplot as plt

    from trackviz.viz import per_player
    seen, drawn = [], []
    real = per_player.draw

    def draw(ax, o, *args, **kwargs):
        seen.append(sorted(o.values.index))
        return real(ax, o, *args, **kwargs)
    monkeypatch.setattr(per_player, "draw", draw)
    for who in (True, {26766}):
        clip = video.passage(scene, 27783, 27784, [layers.get("offside")], who=who)
        seen.clear()
        for i, j, u in clip.ticks:
            c = video._draw(clip.scene, clip.layers, clip.series, clip.figure, clip.keys[i],
                            clip.keys[j], u, figure_only=True)
            plt.close(c.fig)
        drawn.append(list(seen))
    assert drawn[0] == drawn[1] and any(set(v) - {26766} for v in drawn[0])


@requires_data
def test_a_smoothed_passage_reads_the_frames_either_side_of_it(scene):
    """With `smooth=5` the layer runs on the two tracked frames before the passage and the two
    after, and on none in between; a field that steps from 0 to 1 on the passage's first frame
    is smoothed there by the frames before it, while the clip keeps the passage's frames."""
    seen = []

    class Step(layers.Layer):
        name, citation, licence, verdict, provenance, recomputes = (
            "step", "-", "MIT", "IMPLEMENT", "derived", True)

        def compute(self, ctx):
            seen.append(int(ctx.frame["frame_id"]))
            on = float(int(ctx.frame["frame_id"]) >= FIRST)
            return Surface(x=np.arange(3.0), y=np.arange(2.0), values=np.full((2, 3), on),
                           style="space")
    clip = video.passage(scene, FIRST, LAST, [Step()], smooth=5)
    assert seen == list(range(FIRST - 2, LAST + 3)) and len(clip.keys) == LAST - FIRST + 1
    first = clip.keys[0].outputs[0][0].values
    assert 0 < first.min() < 1
    list(video.frames(clip))
    assert len(seen) == LAST - FIRST + 5


@requires_data
def test_frames_drawn_in_two_processes_are_the_frames_drawn_in_one(scene):
    """Thirteen frames in three tasks, two processes drawing them, against one process."""
    clip = video.passage(scene, FIRST, FIRST + 4, [layers.get("movement")])
    tasks = -(-len(clip.ticks) // video.CHUNK)
    assert (len(clip.ticks), tasks, video.workers(2, tasks)) == (13, 3, 2)
    one, two = list(video.frames(clip, jobs=1)), list(video.frames(clip, jobs=2))
    assert len(one) == len(two) == 13
    assert all(np.array_equal(a, b) for a, b in zip(one, two))


@requires_data
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg not on the PATH")
def test_the_mp4_is_h264_at_30_fps_in_yuv420p_with_even_sides(scene, tmp_path):
    """Read back from the file itself: h264 in yuv420p, 30 frames a second, every frame of the
    clip, both sides even, and libx264's own note of its crf 18 in the stream; a clip whose frame
    fails leaves no mp4 behind."""
    import json
    import subprocess
    clip = video.passage(scene, FIRST, LAST, [layers.get("movement")], size=(13.33, 7.5))
    out = video.write(clip, tmp_path / "clip.mp4", jobs=1)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames", "-of", "json",
         str(out)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    assert (probe["codec_name"], probe["pix_fmt"], probe["r_frame_rate"]) == (
        "h264", "yuv420p", "30/1")
    assert int(probe["nb_read_frames"]) == len(clip.ticks) == 7
    assert probe["width"] % 2 == 0 and probe["height"] % 2 == 0
    assert probe["width"] == int(13.33 * video.DPI) + 1        # 1919 pixels, padded to 1920
    assert b"x264" in out.read_bytes() and b"crf=18.0" in out.read_bytes()

    real = video.frames

    def failing(clip, jobs):
        yield next(iter(real(clip, jobs)))
        raise RuntimeError("a frame failed")
    import unittest.mock
    with unittest.mock.patch.object(video, "frames", failing), pytest.raises(RuntimeError):
        video.write(clip, tmp_path / "broken.mp4", jobs=1)
    assert not (tmp_path / "broken.mp4").exists()


@requires_data
def test_an_annealing_s_search_plays_step_by_step_on_its_frame(scene):
    """The frame the search started from held, each best step reached in turn on a straight
    line, the suggestion held; the first and the last frames drawn as the suggestion's figure on
    the frame it started from and at its last step, pixel for pixel, the objective's value at
    that step in the legend and the moved players keyed on both. The objective is pitch
    control's, whose field has one top on every frame; a field that sets its own per frame takes
    the clip's largest, so it can be fainter than its figure alone."""
    pytest.importorskip("databallpy")
    pytest.importorskip("accessible_space")
    import matplotlib.pyplot as plt

    from trackviz import annealing
    s = annealing.suggest(scene.at(28163), "control", iterations=40)
    best = sorted(set(s.steps.loc[s.steps["best"], "iteration"]))
    clip = video.search(s, step_s=0.1, hold_s=0.1)
    assert len(clip.keys) == len(best) + 1
    assert len(clip.ticks) == 3 + 3 * len(best) + 3
    drawn = list(video.frames(clip, jobs=1))
    k = best[-1]
    lay = [s.objectives[0].layer()]
    c = canvas.figure(scene, s.at(k), lay, notes=s.notes(s.at(k), f"At step {k}"), **clip.figure)
    assert np.array_equal(video.pixels(c), drawn[-1])
    plt.close(c.fig)
    # the frame the search started from, nobody moved yet, already keys the moved players
    c = canvas.figure(scene, s.start, lay, notes=s.notes(s.start, "At step 0"), **clip.figure)
    assert np.array_equal(video.pixels(c), drawn[0]) and clip.figure["origins"] == "always"
    assert canvas.MOVED in {t.get_text() for t in c.legend.ax.texts}
    plt.close(c.fig)
    with pytest.raises(ValueError, match="steps is"):
        video.search(s, steps="all")
