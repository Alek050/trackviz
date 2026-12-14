"""maps.py: event maps over a span, read on a made-up match whose answers are known and on the
open data. Each map turns the second half so the team in focus attacks left to right; the move is
the provider's team possession cut at half-time, numbered and linked, its passes stopping at the
next disc's edge and its shot where the ball crosses the goal line; the runs, the line-breaking
passes, the presses and the zones keep what their keywords ask; a map's figure draws no player,
ball or ring, keys the count of what it draws for whom it is drawn and the attacking direction, and
runs its paths to their ends; and the video and the 3D page leave maps out."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, maps
from trackviz.io import Match
from trackviz.style import TOKEN_M

matplotlib.use("Agg")

ROSTER = pd.DataFrame({"player_id": [1, 2, 11], "team_id": [10, 10, 20],
                       "team": ["home", "home", "away"], "jersey_number": [9, 10, 7],
                       "short_name": ["A. Nine", "B. Ten", "C. Seven"],
                       "position": ["CF", "AM", "CF"]})
MATCH = Match(7, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              ROSTER, {"home_team": {"short_name": "Home FC"},
                       "away_team": {"short_name": "Away FC"}})
COLUMNS = ("event_id", "event_type", "player_id", "team_id", "period", "frame_start", "frame_end",
           "x_start", "y_start", "x_end", "y_end", "end_type", "carry", "pass_outcome",
           "first_player_possession_in_team_possession",
           "last_player_possession_in_team_possession", "furthest_line_break",
           "player_targeted_x_reception", "player_targeted_y_reception",
           "player_targeted_x_pass", "player_targeted_y_pass", "event_subtype",
           "associated_player_possession_event_id")


def _track(f: np.ndarray, pid: int) -> tuple[np.ndarray, np.ndarray]:
    """Where each made-up player stands on frames `f`, in the tracking's frame."""
    k = f % 100
    return {1: (-30 + 0.4 * k, np.full(len(f), 10.0)), 2: (-10 + 0.3 * k, np.full(len(f), -15.0)),
            11: (20 - 0.2 * k, np.zeros(len(f)))}[pid]


def _scene(rows: list[dict], ball: dict[int, tuple[float, float]] | None = None,
           phases: list[tuple[int, int]] = ()):
    """A made-up match of 200 frames, the first 100 the first half, home attacking left to right
    in it and right to left in the second, its events `rows` as the scene holds them, on the
    tracking, the ball where `ball` puts it and at the centre spot elsewhere."""
    from trackviz.scene import Scene
    f = np.arange(200)
    period = np.where(f < 100, 1, 2)
    clock = np.where(f < 100, f / 10, 2700 + (f - 100) / 10)
    bx, by = np.zeros(200), np.zeros(200)
    for k, (x, y) in (ball or {}).items():
        bx[k], by[k] = x, y
    frames = pd.DataFrame({"frame_id": f, "period": period, "clock_s": clock, "ball_x": bx,
                           "ball_y": by}).set_index("frame_id", drop=False)
    players = pd.concat([pd.DataFrame({"frame_id": f, "period": period, "player_id": pid,
                                       "team": team, "x": _track(f, pid)[0],
                                       "y": _track(f, pid)[1]})
                         for pid, team in ((1, "home"), (2, "home"), (11, "away"))])
    events = pd.DataFrame([dict.fromkeys(COLUMNS, np.nan) | r for r in rows])
    for flag in ("carry", "first_player_possession_in_team_possession",
                 "last_player_possession_in_team_possession"):
        events[flag] = events[flag].astype("boolean")
    marks = pd.DataFrame({"kind": pd.Series(dtype=str), "frame_start": pd.Series(dtype=int),
                          "team_id": pd.Series(dtype=int)})
    return Scene(MATCH, frames, players.sort_values("frame_id", kind="stable", ignore_index=True),
                 events, marks, pd.DataFrame(phases, columns=["frame_start", "frame_end"]))


def _pp(eid, pid, frames, start, end, first=True, last=True, **kw) -> dict:
    """A player possession, one team possession of its own unless `first` and `last` say not."""
    team = 20 if pid == 11 else 10
    return {"event_id": eid, "event_type": "player_possession", "player_id": pid, "team_id": team,
            "period": 1 if frames[0] < 100 else 2, "frame_start": frames[0],
            "frame_end": frames[1], "x_start": start[0], "y_start": start[1], "x_end": end[0],
            "y_end": end[1], "end_type": "pass", "carry": False,
            "first_player_possession_in_team_possession": first,
            "last_player_possession_in_team_possession": last} | kw


# Home ends the first half on the ball and starts the second with it, which the provider's flag
# leaves as one team possession; then the away team's; then home's move of three possessions,
# 2's a carry, 1's last a shot that crosses the goal line on frame 150
MOVE = [_pp("h1", 1, (90, 95), (0, 0), (5, 0), last=False),
        _pp("h2", 2, (101, 104), (0, 0), (3, 0), first=False),
        _pp("z", 11, (106, 112), (20, 0), (15, 0)),
        _pp("a", 1, (120, 125), (10, 5), (8, 5), last=False),
        _pp("b", 2, (128, 136), (-5, -10), (-12, -8), first=False, last=False, carry=True),
        _pp("c", 1, (140, 142), (-30, 2), (-31, 2), first=False, end_type="shot"),
        {"event_id": "r", "event_type": "off_ball_run", "player_id": 1, "team_id": 10,
         "period": 2, "frame_start": 126, "frame_end": 134, "event_subtype": "behind",
         "associated_player_possession_event_id": "b"}]
SHOT = {142 + k: (-31 - 3.0 * k, 2 + 0.1 * k) for k in range(30)}


def test_a_move_is_the_provider_s_team_possession_numbered_and_linked():
    """The move under way at frame 130, or the one its run is tied to, is home's three
    possessions, turned for the second half: each first touch a disc holding the shirt number, each
    pass from where its possession ended to where the next began, stopping half a token short,
    2's carry his tracked path, and the shot from 1's last touch to where the ball crosses the goal
    line, frame 150; the span is the move's, in the score bug's words."""
    scene = _scene(MOVE, ball=SHOT)
    for lay in (layers.get("move_map"), layers.get("move_map", event="r")):
        carry, passes, shot, discs = layers.run(lay, scene.at(130))
        assert [m.number for m in discs.marks] == ["9", "10", "9"]
        assert [tuple(m.xy[0]) for m in discs.marks] == [(-10.0, -5.0), (5.0, 10.0), (30.0, -2.0)]
        (a, b) = (m.xy for m in passes.marks)
        assert tuple(a[0]) == (-8.0, -5.0) and tuple(b[0]) == (12.0, 8.0)
        for arrow, disc in ((a, (5.0, 10.0)), (b, (30.0, -2.0))):
            assert np.hypot(*(arrow[1] - disc)) == pytest.approx(TOKEN_M / 2)
        assert tuple(shot.marks[0].xy[0]) == (31.0, -2.0)
        assert shot.marks[0].xy[1] == pytest.approx((55.0, -2.8))
        assert shot.style == "shots" and passes.style == "move"
        f = np.arange(128, 137)
        x, y = _track(f, 2)
        assert carry.points["path"].unique().tolist() == ["b"]
        assert carry.points["x"].tolist() == pytest.approx(-x) and carry.points["y"].tolist() \
            == pytest.approx(-y)
        assert lay.title(scene.at(130)) == "Home FC's move to a shot"
        assert lay.stretch(scene.at(130)) == maps.Stretch(120, 142, "2H 45:02–45:04")
    (none,) = layers.run(layers.get("move_map"), scene.at(113))
    assert not none.marks
    assert layers.get("move_map").title(scene.at(113)) == "No move under way at this moment"
    first, second = (layers.get("move_map").stretch(scene.at(f)) for f in (92, 102))
    assert (first.first, first.last, second.first, second.last) == (90, 95, 101, 104)


def test_spans_are_the_match_its_half_the_phase_the_possession_or_a_pair_of_frames():
    scene = _scene(MOVE, phases=[(0, 49), (60, 99), (100, 199)])
    at = scene.at(130)
    assert maps.stretch(scene, 130, "match") == (0, 199, "Whole match")
    assert maps.stretch(scene, 130, "half") == (100, 199, "Second half")
    assert maps.stretch(scene, 70, "phase") == (60, 99, "1H 00:06–00:09")
    assert maps.stretch(scene, 55, "phase") is None
    assert maps.stretch(scene, 130, "possession") == (120, 142, "2H 45:02–45:04")
    assert maps.stretch(scene, 98, (10, 120)) == (10, 120, "1H 00:01–2H 45:02")
    assert layers.get("run_map", span="half").stretch(at) == (100, 199, "Second half")
    for bad in ("season", (20, 10), (1, 2, 3)):
        with pytest.raises(ValueError, match="span"):
            layers.get("run_map", span=bad)


@requires_data
def test_every_team_possession_is_one_team_s_in_one_half_and_a_flag_last_closes_its_own():
    """On every match each team possession, the provider's cut at half-time, is one team's in
    one half, and a possession the provider flags last is the last of the one it is in."""
    from trackviz.io.skillcorner import match_ids, read_events
    for m in match_ids():
        pp = maps.possessions(read_events(m))
        g = pp.groupby("team_possession")
        assert (g["team_id"].nunique() == 1).all() and (g["period"].nunique() == 1).all(), m
        closing = pp[pp["last_player_possession_in_team_possession"].astype(bool)]
        assert (closing["frame_end"] == closing["last_frame"]).all(), m


RUNS = [{"event_id": eid, "event_type": "off_ball_run", "player_id": pid,
         "team_id": 20 if pid == 11 else 10, "period": 1 if a < 100 else 2, "frame_start": a,
         "frame_end": b, "event_subtype": sub}
        for eid, pid, a, b, sub in (("r1", 1, 10, 20, "behind"), ("r2", 1, 160, 170, "support"),
                                    ("r3", 2, 30, 40, "behind"), ("r4", 11, 50, 60, "behind"))]


def test_the_runs_map_draws_each_run_on_its_own_tracked_path():
    """Each run is its runner's tracked path over its frames, a path of its own named by the run,
    the second half's turned; the team's, one player's or the subtypes asked for are kept, and
    the count is the runs drawn."""
    scene = _scene(RUNS)
    team = layers.run(layers.get("run_map"), scene.at(0))[0]
    assert team.count == 3 and team.style == "runs" and team.heading == "Off-ball runs"
    assert sorted(team.points["path"].unique()) == ["r1", "r2", "r3"]
    second = team.points[team.points["path"] == "r2"]
    x, y = _track(np.arange(160, 171), 1)
    assert second["x"].tolist() == pytest.approx(-x) and second["y"].tolist() == pytest.approx(-y)
    first = team.points[team.points["path"] == "r1"]
    assert first["x"].tolist() == pytest.approx(_track(np.arange(10, 21), 1)[0])
    one = layers.run(layers.get("run_map", player=1), scene.at(0))[0]
    assert sorted(one.points["path"].unique()) == ["r1", "r2"] and one.count == 2
    behind = layers.run(layers.get("run_map", subtypes={"behind"}), scene.at(0))[0]
    assert sorted(behind.points["path"].unique()) == ["r1", "r3"]
    away = layers.run(layers.get("run_map", team="away"), scene.at(0))[0]
    assert away.count == 1
    assert layers.get("run_map", player=1).title(scene.at(0)) == "A. Nine's off-ball runs"
    with pytest.raises(ValueError, match="subtypes"):
        layers.get("run_map", subtypes={"sprint"})


LINE_BREAKS = [
    _pp("lb1", 1, (60, 62), (0, 0), (0, 0), pass_outcome="successful",
        furthest_line_break="last", player_targeted_x_reception=20.0,
        player_targeted_y_reception=5.0),
    _pp("lb2", 2, (175, 177), (0, 0), (0, 0), pass_outcome="successful",
        furthest_line_break="first", player_targeted_x_pass=-15.0, player_targeted_y_pass=-5.0),
    _pp("lb3", 1, (65, 66), (5, 5), (5, 5), pass_outcome="unsuccessful",
        furthest_line_break="second_last", player_targeted_x_reception=25.0,
        player_targeted_y_reception=10.0),
    _pp("lb4", 11, (70, 72), (10, 0), (10, 0), pass_outcome="successful",
        furthest_line_break="first", player_targeted_x_reception=-5.0,
        player_targeted_y_reception=0.0),
    _pp("plain", 1, (80, 82), (0, 0), (0, 0), pass_outcome="successful",
        player_targeted_x_reception=30.0, player_targeted_y_reception=0.0)]


def test_line_breaking_passes_are_the_provider_s_for_and_against():
    """A pass the provider marks as breaking a line, completed by default, each an arrow from
    where it was struck to where it was received, or to its target at the pass where there is
    no reception, in the home team's frame, the second half turned; each team's apart, in its
    shirt and counted; a pass that breaks no line left out."""
    scene = _scene(LINE_BREAKS)
    own, against = layers.run(layers.get("line_break_map"), scene.at(0))
    assert own.count == 2 and against.count == 1 and own.style == against.style == "kit"
    assert own.heading == "Home FC" and against.heading == "Away FC"
    assert {tuple(map(tuple, m.xy)) for m in own.marks} == {((0.0, 0.0), (20.0, 5.0)),
                                                             ((-0.0, -0.0), (15.0, 5.0))}
    assert [tuple(map(tuple, m.xy)) for m in against.marks] == [((10.0, 0.0), (-5.0, 0.0))]
    assert {m.team for m in own.marks} == {"home"} and against.marks[0].team == "away"
    tried = layers.run(layers.get("line_break_map", completed=False, passes="for"), scene.at(0))
    assert len(tried) == 1 and tried[0].count == 3
    lay = layers.get("line_break_map", passes="against", team="away")
    (theirs,) = layers.run(lay, scene.at(0))
    assert theirs.count == 2 and lay.title(scene.at(0)) == "Line-breaking passes against Away FC"


def test_the_press_density_is_the_team_s_presses_smoothed_as_they_predict():
    """The kernel's width is the data's own by leave-one-out likelihood: on two tight foci far
    apart it is under a third of what Scott's rule, which reads one Gaussian, gives the same
    points, and on one Gaussian blob it lands near the normal reference. The map counts the
    team's presses of the four kinds that are pressure, the second half's turned onto the first's
    spot, draws their density at full strength at its peak, and none, saying why, for too few."""
    rng = np.random.default_rng(0)
    foci = np.r_[rng.normal((-20, 0), 2.0, (60, 2)), rng.normal((20, 0), 2.0, (60, 2))]
    scott = foci.std(axis=0).mean() * len(foci) ** (-1 / 6)
    assert maps.bandwidth(foci) < scott / 3
    blob = rng.normal(0, 5.0, (400, 2))
    assert maps.bandwidth(blob) == pytest.approx(5.0 * 400 ** (-1 / 6), rel=0.35)
    rows = [{"event_id": f"p{k}", "event_type": "on_ball_engagement", "player_id": 1,
             "team_id": 10, "period": p, "frame_start": a + k, "frame_end": a + k,
             "x_start": s * (30 + rng.normal(0, 1.5)), "y_start": s * (10 + rng.normal(0, 1.5)),
             "event_subtype": "pressing" if k % 2 else "pressure"}
            for p, a, s in ((1, 80, 1.0), (2, 180, -1.0)) for k in range(12)]
    rows += [{"event_id": f"o{k}", "event_type": "on_ball_engagement", "player_id": 1,
              "team_id": 10, "period": 1, "frame_start": 10 + k, "frame_end": 10 + k,
              "x_start": -40.0, "y_start": -20.0, "event_subtype": "other"} for k in range(5)]
    scene = _scene(rows)
    (field,) = layers.run(layers.get("press_map"), scene.at(0))
    assert field.count == 24 and field.style == "pressure" and np.nanmax(field.values) == 1.0
    j, i = np.unravel_index(np.argmax(field.values), field.values.shape)
    assert abs(field.x[i] - 30) < 3 and abs(field.y[j] - 10) < 3
    with_other = layers.run(layers.get("press_map", subtypes=(*maps.PRESSES, "other")),
                            scene.at(0))[0]
    assert with_other.count == 29
    few = layers.get("press_map", span=(0, 85))
    (none,) = layers.run(few, scene.at(0))
    assert isinstance(none, layers.Marks) and none.count == 6
    assert few.title(scene.at(0)) == "6 presses by Home FC, too few to map"
    assert few.definition(scene.at(0)) == ("Each press is where a defender engaged the player on "
                                           "the ball")


def test_a_zone_takes_the_team_with_more_than_its_share_of_possessions():
    """The provider's channels by sixths of the length: 12 home possessions and 3 away, turned
    from the second half, take a zone for home; 2 and 10 one for the away team; 6 and 6 none; 4
    alone fewer than the 10 from which one more possession moves a zone's share by less than the
    band between 45% and 55%, 1/(n + 1) at the most, as 5 do at 60% and 7 at 57%."""
    rows = [_pp(f"a{k}", 1, (k, k), (-26, 0), (-26, 0)) for k in range(12)]
    rows += [_pp(f"b{k}", 11, (110 + k, 110 + k), (26, 0), (26, 0)) for k in range(3)]
    rows += [_pp(f"c{k}", pid, (20 + k, 20 + k), (26, 0), (26, 0))
             for k, pid in enumerate([1] * 6 + [11] * 6)]
    rows += [_pp(f"d{k}", 1, (40 + k, 40 + k), (44, 27), (44, 27)) for k in range(4)]
    rows += [_pp(f"e{k}", pid, (50 + k, 50 + k), (-44, -27), (-44, -27))
             for k, pid in enumerate([1] * 2 + [11] * 10)]
    lay = layers.get("zone_map")
    assert lay.least == 10 and layers.get("zone_map", share=0.6).least == 5
    assert layers.get("zone_map", share=0.57).least == 7
    (zones,) = layers.run(lay, _scene(rows).at(0))
    held = {(m.team, tuple(np.round(m.xy.mean(axis=0), 2))) for m in zones.marks}
    assert held == {("home", (-26.25, 0.0)), ("away", (-43.75, -27.08))}
    assert {m.text for m in zones.marks} == {"Home FC", "Away FC"}
    with pytest.raises(ValueError, match="share"):
        layers.get("zone_map", share=0.5)


@requires_data
def test_a_map_s_figure_draws_no_player_ball_or_ring_and_keys_its_counts_and_direction():
    """On a real frame the runs map's figure carries no token, no ball and no carrier's ring:
    its legend is a band of the count in a disc and the attacking direction, the span stands in
    the score bug where the clock does, and the caption defines the run before its credit. A map
    beside a layer of one frame, with a preset or beside a map of another span is refused."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from trackviz.scene import Scene
    from trackviz.viz import canvas, players
    scene = Scene.load(1996435)
    lay = layers.get("run_map")
    c = canvas.figure(scene, 28183, [lay])
    drawn = (TOKEN_M / 2, TOKEN_M / 2 + players.RING_M, players.BALL_M)
    try:
        assert not [p for p in c.ax.patches if isinstance(p, Circle)
                    and np.isclose(p.get_radius(), drawn).any()]
        words = [t.get_text() for t in c.legend.ax.texts]
        assert c.legend.flow == "across" and words == ["Off-ball runs", "Attacking direction"]
        count = layers.run(lay, scene.at(28183))[0].count
        assert count == ((scene.events["event_type"] == "off_ball_run")
                         & (scene.events["team_id"] == scene.match.team_ids["home"])).sum()
        lines = sorted(c.fig.texts, key=lambda t: (-t.get_position()[1], t.get_position()[0]))
        caption = " ".join(t.get_text() for t in lines)
        assert caption.index("An off-ball run is") < caption.index("Off-ball runs by SkillCorner")
        assert "On the ball" not in words
    finally:
        plt.close(c.fig)
    for wrong in ([lay, layers.get("movement")], [lay, layers.get("press_map", span="half")]):
        with pytest.raises(ValueError, match="map"):
            canvas.figure(scene, 28183, wrong)
    with pytest.raises(ValueError, match="preset"):
        canvas.figure(scene, 28183, [lay], preset="diagonal_inside_the_block")


def test_maps_stay_out_of_the_3d_page_and_the_video():
    """No map is among the 3D page's default layers, and the page's export and the video refuse
    one, as the page refuses an arrow or a disc of any layer, which it does not draw."""
    from trackviz.viewer import layers as on_turf
    from trackviz.viz import video
    names = {n for n, cls in layers.available().items() if issubclass(cls, maps.Map)}
    assert names == {"move_map", "run_map", "line_break_map", "press_map", "zone_map"}
    assert not names & set(on_turf.default())
    scene = _scene(RUNS)
    with pytest.raises(ValueError, match="2D alone"):
        on_turf.export([scene.at(0)], [layers.get("run_map")], [1, 2, 11], {})
    with pytest.raises(ValueError, match="never in a video"):
        video.passage(scene, 0, 10, [layers.get("run_map")])

    class Arrow(layers.Layer):
        name, citation, licence, verdict, provenance, recomputes = (
            "toy_arrow", "x", "MIT", "IMPLEMENT", "derived", True)

        def compute(self, ctx):
            return layers.Marks(marks=(layers.Mark("arrow", np.array([(0.0, 0.0), (5.0, 0.0)])),),
                                style="options")

    with pytest.raises(ValueError, match="2D alone"):
        on_turf.export([scene.at(0)], [Arrow()], [1, 2, 11], {})


def test_a_map_counts_what_it_draws_for_whom_it_is_drawn_and_runs_its_paths_to_their_ends(
        monkeypatch):
    """The disc holds how many runs are drawn: the team's three, or with one player chosen his
    one; and a span that ends before a run does still draws its path whole, every point before
    the frame it is drawn at, so none of it fades as what came next."""
    import matplotlib.pyplot as plt
    from trackviz.viz import canvas, furniture, paths
    numbers, seen = [], []
    disc, draw = furniture.Legend.disc, paths.draw

    def counted(self, colour, number, label):
        numbers.append(number)
        return disc(self, colour, number, label)

    def drawn(ax, o, ctx, *args, **kwargs):
        seen.append((o, ctx))
        return draw(ax, o, ctx, *args, **kwargs)

    monkeypatch.setattr(furniture.Legend, "disc", counted)
    monkeypatch.setattr(paths, "draw", drawn)
    scene = _scene(RUNS)
    for who, span in ((True, "match"), ({2}, "match"), (True, (0, 15))):
        plt.close(canvas.figure(scene, 0, [layers.get("run_map", span=span)], who=who).fig)
    assert numbers == ["3", "1", "1"]
    assert all((o.points["frame_id"] <= ctx.frame["frame_id"]).all() for o, ctx in seen)
    assert seen[-1][0].points["frame_id"].max() == 20
