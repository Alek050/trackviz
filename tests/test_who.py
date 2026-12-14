"""viz/who.py and canvas.figure's `who` and `ends`: each output type kept to the players chosen,
every one, a team, one or several, or none, a lane by either end or by one; the model's output the
same with and without a choice; a figure drawing each type for whom it is asked, its keys kept and
the choice said in its legend, its tables and its words following it, and a layer drawn whole
left whole."""
from collections import defaultdict

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from conftest import requires_data  # noqa: E402
from trackviz import layers  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.layers import Mark, Marks, Paths, PerFrame, PerPair, PerPlayer, Surface  # noqa: E402
from trackviz.viz import canvas, who  # noqa: E402

ROSTER = pd.DataFrame({"player_id": [10, 20, 30], "team": ["home", "home", "away"],
                       "jersey_number": [9, 4, 1], "short_name": ["A. Nine", "B. Four",
                                                                   "C. One"]})
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 1, "away": 2},
              ROSTER, {"home_team": {"short_name": "Home FC"},
                       "away_team": {"short_name": "Away FC"}})
CTX = layers.Context(MATCH, pd.Series({"frame_id": 5, "period": 1, "ball_x": 0.0, "ball_y": 0.0}),
                     ROSTER[["player_id", "team"]].assign(frame_id=5, x=[0.0, 1.0, 2.0], y=0.0))
# every form a choice takes, and the players each picks on CTX
FORMS = [(True, {10, 20, 30}), (False, set()), ("home", {10, 20}), ("away", {30}),
         ({10}, {10}), ({10, 30}, {10, 30})]
LANES = [(10, 30), (20, 30), (30, 10)]


def _outputs():
    return (PerPlayer(values=pd.Series({10: True, 20: True, 30: True}), style="pressure"),
            PerPlayer(values=pd.Series({10: 1.0, 20: 2.0, 30: 4.0}), style="vision"),
            PerPair(pairs=pd.DataFrame({"from_id": [a for a, _ in LANES],
                                        "to_id": [b for _, b in LANES], "value": 0.5})),
            Paths(points=pd.DataFrame({"player_id": [10, 20, 30], "frame_id": 5,
                                       "x": [0.0, 1.0, 2.0], "y": 0.0})),
            Marks(marks=(Mark("point", np.zeros((1, 2)), team="home"),
                         Mark("point", np.zeros((1, 2)), team="away"),
                         Mark("line", np.zeros((2, 2))))),
            Surface(x=np.arange(2.0), y=np.arange(1.0), values=np.zeros((1, 2))),
            PerFrame(value=1.0))


@pytest.mark.parametrize("ends", who.ENDS)
@pytest.mark.parametrize("form, picked", FORMS)
def test_each_output_type_keeps_what_the_choice_picks_in_each_form(form, picked, ends):
    """A ring, a number's ring and a path by their player, the number keeping the frame's largest
    as its top; a lane by either end, or by the one `ends` names; a mark by its team and one with
    no team always; a field and a value per frame as they are."""
    flag, number, lanes, trail, marks, field, curve = (who.keep(o, CTX, form, ends)
                                                       for o in _outputs())
    assert set(flag.values.index) == set(number.values.index) == picked
    assert set(trail.points["player_id"]) == picked
    assert number.vmax == (None if form is True else 4.0)
    near = {"both": lambda a, b: a in picked or b in picked, "from": lambda a, b: a in picked,
            "to": lambda a, b: b in picked}[ends]
    assert list(zip(lanes.pairs["from_id"], lanes.pairs["to_id"])) == [
        (a, b) for a, b in LANES if near(a, b)]
    teams = {form} if isinstance(form, str) else set(ROSTER.set_index("player_id").loc[
        sorted(picked), "team"])
    assert [m.team for m in marks.marks] == [t for t in ("home", "away", None)
                                             if t is None or t in teams]
    full = _outputs()
    assert field.values is not None and np.array_equal(field.values, full[5].values)
    assert curve.value == full[6].value


def test_keep_leaves_the_output_as_the_model_gave_it():
    """The choice makes new outputs and leaves the ones the model returned untouched."""
    outs = _outputs()
    before = [o.values.copy() for o in outs[:2]] + [outs[2].pairs.copy(), outs[3].points.copy()]
    for o in outs:
        who.keep(o, CTX, {10}, "from")
    for was, o in zip(before[:2], outs[:2]):
        pd.testing.assert_series_equal(o.values, was)
    pd.testing.assert_frame_equal(outs[2].pairs, before[2])
    pd.testing.assert_frame_equal(outs[3].points, before[3])
    assert len(outs[4].marks) == 3 and outs[1].vmax is None


def test_a_choice_the_figure_cannot_read_is_refused():
    """A word that is not a team, ids that are not integers or not players of the match, the
    tracking's trackable_object say, a lone id or an iterator, which the figure would read once
    and find empty after, and ends it does not know all fail before anything is drawn."""
    for form in (True, False, "home", "away", {10}, [10, 30], frozenset()):
        who.check(MATCH, form)
    with pytest.raises(ValueError, match="'home', 'away'"):
        who.check(MATCH, "both")
    with pytest.raises(TypeError, match="integer"):
        who.check(MATCH, {"10"})
    for loose in (10, (i for i in (10,))):
        with pytest.raises(TypeError, match="collection"):
            who.check(MATCH, loose)
    with pytest.raises(ValueError, match="no player of match 1: 99"):
        who.check(MATCH, {10, 99})
    with pytest.raises(ValueError, match="ends"):
        who.check(MATCH, {10}, "either")


def test_the_legend_says_the_choice_in_the_sheet_s_words():
    """A team by its short name, players by number and name, home before away, "No player" for
    False and for no id alike, and which lanes `ends` keeps; nothing for every player."""
    assert who.words(MATCH, True) == []
    assert who.words(MATCH, False) == who.words(MATCH, set()) == [("No player", "")]
    assert who.words(MATCH, frozenset(), "from") == [("No player", ""), (who.LANES["from"], "")]
    assert who.words(MATCH, "away") == [("Away FC", "")]
    assert who.words(MATCH, {30, 20, 10}, "to") == [("4 B. Four", ""), ("9 A. Nine", ""),
                                                     ("1 C. One", ""), (who.LANES["to"], "")]


# ── on the data ─────────────────────────────────────────────────────────────────────────────────

FRAME = 28183


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


@pytest.fixture
def made():
    import matplotlib.pyplot as plt
    figures = []
    yield figures
    for c in figures:
        plt.close(c.fig)


class Five(layers.Layer):
    """One output of each type the choice keeps or leaves, on two home players and one away,
    whose keys the test reads: a ring, a number's ring, three lanes, the first edged, a path, and
    a mark of each team and one of neither."""

    name, citation, licence, verdict, provenance, recomputes = (
        "five", "a test", "MIT", "IMPLEMENT", "derived", True)

    def compute(self, ctx):
        h0, h1, a0 = _three(ctx)
        ids = [h0, h1, a0]
        at = ctx.players.set_index("player_id").loc[ids, ["x", "y"]].to_numpy(float)
        f = int(ctx.frame["frame_id"])
        return (PerPlayer(values=pd.Series(True, index=ids), style="pressure"),
                PerPlayer(values=pd.Series([1.0, 2.0, 4.0], index=ids), style="vision",
                          key={"Four": 4.0}),
                PerPair(pairs=pd.DataFrame({"from_id": [h0, h1, a0], "to_id": [a0, a0, h0],
                                            "value": 0.5, "edge": ["accent", "", ""],
                                            "label": ["Safest", "", ""]}),
                        style="options", key={"Half": 0.5}),
                Paths(points=pd.DataFrame({"player_id": ids * 2, "frame_id": [f - 1] * 3 + [f] * 3,
                                           "x": np.r_[at[:, 0] - 1, at[:, 0]],
                                           "y": np.r_[at[:, 1], at[:, 1]]}), style="runs",
                      heading="A path"),
                Marks(marks=(Mark("point", at[:1], text="Home's mark", team="home"),
                             Mark("point", at[2:], text="Away's mark", team="away"),
                             Mark("line", np.array([[0.0, -30.0], [0.0, 30.0]]), text="A line")),
                      style="line_breaks"))


class Field(layers.Layer):
    """A field, the model's whoever is chosen."""

    name, citation, licence, verdict, provenance, recomputes = (
        "field", "a test", "MIT", "IMPLEMENT", "derived", True)

    def compute(self, ctx):
        return Surface(x=np.array([-10.0, 10.0]), y=np.array([-5.0, 5.0]),
                       values=np.full((2, 2), 0.5), style="space")


def _three(ctx):
    """Two home players and one away player of the frame, by id."""
    p = ctx.players.sort_values("player_id")
    home = p.loc[p["team"] == "home", "player_id"].astype(int).tolist()
    away = p.loc[p["team"] == "away", "player_id"].astype(int).tolist()
    return home[0], home[1], away[0]


def _spy(monkeypatch):
    """What each renderer is handed, by output type."""
    seen = defaultdict(list)
    for module in (canvas.per_player, canvas.per_pair, canvas.paths, canvas.marks, canvas.surface):
        def draw(ax, o, *args, _real=module.draw, **kwargs):
            seen[type(o).__name__].append(o)
            return _real(ax, o, *args, **kwargs)
        monkeypatch.setattr(module, "draw", draw)
    return seen


@requires_data
def test_a_figure_draws_each_output_type_for_whom_it_is_asked(scene, made, monkeypatch):
    """At frame 28183 of 1996435, every form of `who` and, for one player, each of `ends`: each
    renderer is handed what `who.keep` keeps; the legend keeps every key, the edged lane's and
    the home mark's words when the choice draws neither, and says the choice under "Drawn for";
    and a field is drawn as the model gives it whoever is chosen."""
    h0, h1, a0 = _three(scene.at(FRAME))
    home = set(scene.at(FRAME).players.query("team == 'home'")["player_id"].astype(int))
    forms = [(True, "both", {h0, h1, a0}), ("home", "both", {h0, h1}), ("away", "both", {a0}),
             ({h0}, "both", {h0}), ({h0}, "from", {h0}), ({h0}, "to", {h0}),
             ({h1, a0}, "both", {h1, a0}), (False, "both", set())]
    lane_ends = [(h0, a0), (h1, a0), (a0, h0)]
    for form, ends, picked in forms:
        seen = _spy(monkeypatch)
        c = canvas.figure(scene, FRAME, [Five()], legend="side", who=form, ends=ends)
        made.append(c)
        flag, number = seen["PerPlayer"]
        assert set(flag.values.index) == set(number.values.index) == picked, form
        (trail,) = seen["Paths"]
        assert set(trail.points["player_id"]) == picked
        near = {"both": lambda a, b: a in picked or b in picked,
                "from": lambda a, b: a in picked, "to": lambda a, b: b in picked}[ends]
        (lanes,) = seen["PerPair"]
        assert list(zip(lanes.pairs["from_id"], lanes.pairs["to_id"])) == [
            e for e in lane_ends if near(*e)], (form, ends)
        (marks,) = seen["Marks"]
        teams = ({form} if isinstance(form, str) else
                 {"home" if p in home else "away" for p in picked})
        assert [m.team for m in marks.marks] == [t for t in ("home", "away", None)
                                                 if t is None or t in teams]
        texts = [x.get_text() for x in c.legend.ax.texts]
        assert {"Half", "Safest", "Home's mark"} <= set(texts), form
        said = who.words(scene.match, form, ends)
        assert (who.DRAWN_FOR in texts) == bool(said) and {w for w, _ in said} <= set(texts)
        monkeypatch.undo()
    seen = _spy(monkeypatch)
    made.append(canvas.figure(scene, FRAME, [Field()], legend="side", who={h0}))
    (field,) = seen["Surface"]
    assert np.array_equal(field.values, np.full((2, 2), 0.5))


@requires_data
def test_the_model_s_output_is_the_same_with_and_without_the_choice(scene, made, monkeypatch):
    """Pressing Intensity and the movement at 28183, run once for every player and once with one
    attacker chosen: each layer's outputs as `run` returns them are equal, value for value, so
    the choice hides what it draws and never reaches the model."""
    pytest.importorskip("unravel")
    (lanes, total) = layers.run(layers.get("pressing_intensity"), scene.at(FRAME))
    attacker = int(total.values.index[0])
    ran = []
    real = canvas.run

    def spy(lay, ctx):
        out = real(lay, ctx)
        ran.append(out)
        return out
    monkeypatch.setattr(canvas, "run", spy)
    lays = [layers.get("pressing_intensity"), layers.get("movement")]
    for form in (True, {attacker}):
        made.append(canvas.figure(scene, FRAME, lays, who=form))
    every, one = ran[:2], ran[2:]
    for a, b in zip(every, one):
        for x, y in zip(a, b):
            assert type(x) is type(y)
            if isinstance(x, PerPair):
                pd.testing.assert_frame_equal(x.pairs, y.pairs)
            elif isinstance(x, PerPlayer):
                pd.testing.assert_series_equal(x.values, y.values)
                assert x.vmax == y.vmax
            elif isinstance(x, Paths):
                pd.testing.assert_frame_equal(x.points, y.points)
    assert len(lanes.pairs) > len(lanes.pairs[lanes.pairs["to_id"] == attacker]) > 0


@requires_data
def test_the_tables_and_the_words_follow_the_choice(scene, made, monkeypatch):
    """Beside the pitch, the table of the pressure on each attacker at 28183 lists the chosen
    attacker alone, and the passing options' at 28163 the chosen receiver's lane alone; and the
    runs' words at 28168, asked for with `tags`, stand by the chosen runner and by no one when
    another player is chosen."""
    pytest.importorskip("unravel")
    pytest.importorskip("accessible_space")              # the passing options' xC
    from matplotlib.patches import FancyBboxPatch

    from trackviz.viz import per_pair, per_player
    (_, total) = layers.run(layers.get("pressing_intensity"), scene.at(FRAME))
    attacker = int(total.values.index[0])
    (options, *_) = layers.run(layers.get("passing_options"), scene.at(28163))
    receiver = int(options.pairs["to_id"].iloc[0])
    rows = []
    for module in (per_player, per_pair):
        def listing(legend, df, key, *args, _real=module.listing, **kwargs):
            rows.append(set(df[key].astype(int)))
            return _real(legend, df, key, *args, **kwargs)
        monkeypatch.setattr(module, "listing", listing)
    made.append(canvas.figure(scene, FRAME, [layers.get("pressing_intensity")], legend="side",
                              who={attacker}))
    made.append(canvas.figure(scene, 28163, [layers.get("passing_options")], legend="side",
                              who={receiver}))
    assert rows == [{attacker}, {receiver}] and len(options.pairs) > 1
    monkeypatch.undo()
    runs = layers.get("runs")
    words = next(o for o in layers.run(runs, scene.at(28168)) if isinstance(o, PerPlayer))
    runner = int(words.values.index[0])
    other = int(next(p for p in scene.at(28168).players["player_id"]
                     if p not in set(words.values.index)))

    def tags(form):
        c = canvas.figure(scene, 28168, [runs], legend="side", tags=True, who=form)
        made.append(c)
        return [a for a in c.ax.patches if isinstance(a, FancyBboxPatch)]
    assert len(tags({runner})) == 1 and len(tags({other})) == 0


@requires_data
def test_a_layer_drawn_whole_is_left_whole(scene, made, monkeypatch):
    """The offside layer declares itself whole: at a frame with an attacker in an offside
    position, one other player chosen still draws every ring it gives, the line's setter's and
    each attacker's, as it draws them unchosen."""
    lay = layers.get("offside")
    assert lay.whole and not layers.Layer.whole
    frame = next(f for f in range(FRAME - 400, FRAME + 400) if f in scene.frames.index
                 and any(isinstance(o, PerPlayer) and o.style == "offside_position"
                         for o in layers.run(lay, scene.at(f))))
    rings = [o for o in layers.run(lay, scene.at(frame))
             if isinstance(o, PerPlayer) and not canvas.per_player.worded(o)]
    seen = _spy(monkeypatch)
    made.append(canvas.figure(scene, frame, [lay], legend="side",
                              who={int(rings[0].values.index[0])}))
    drawn = seen["PerPlayer"]
    assert [set(o.values.index) for o in drawn] == [set(o.values.index) for o in rings]
