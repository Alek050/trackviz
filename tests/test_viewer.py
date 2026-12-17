"""viewer/: the page reads the comet's measures from the data and draws no bloom; no file of the
package names a match, a player or a competition; any layer, a plugin's through its entry point
included, is packed for the page by output type with the 2D renderers' colours and widths, OBSO
on the package's xG; a window's binary reads back as it was packed; on the data the provider's
filters and an annealing's search travel as the page plays them; and over bodies that stand the
drawn ball sits on the head at a header, on a boot at a kick along the turf, on the body within
reach at a change no event lists, and goes with a goalkeeper who holds it. The prototype's build
script starts no second build from the layers' process, and the window check stops before a
longer build the graphics card cannot hold."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, style
from trackviz.io import Match
from trackviz.layers import Mark, Marks, Paths, PerFrame, PerPair, PerPlayer, Surface
from trackviz.viewer import layers as on_turf
from trackviz.viewer import pack
from trackviz.viz import per_pair, per_player

SRC = Path(__file__).parent.parent / "src" / "trackviz"
PAGE = (SRC / "viewer" / "page.html").read_text()
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})


def test_the_page_writes_none_of_the_comet_s_measures_and_reads_them_from_the_style():
    """Every pair of the comet's widths and opacities, the underlay's share and the bold path's
    are trackviz.style's, which the data carries; written into the page as numbers, or a legend's
    swatch as percentages, they would drift from it."""
    pairs = (style.COMET_M, style.COMET_ALPHA, style.UNDER_M, style.AHEAD_ALPHA,
             style.BOLD_AHEAD_ALPHA)
    for a, b in pairs:
        assert not re.search(rf"(?<![\d.]){re.escape(f'{a:g}')}\s*,\s*{re.escape(f'{b:g}')}"
                             r"(?![\d])", PAGE), (a, b)
    assert not re.search(rf"\*=?\s*{re.escape(f'{style.UNDER_SHARE:g}')}(?![\d])", PAGE)
    # the same opacities as percentages, as a legend's swatch would write them
    for a, b in (style.COMET_ALPHA, style.AHEAD_ALPHA, style.BOLD_AHEAD_ALPHA):
        percent = [rf"(?<![\d.]){v * 100:g}%" for v in (a, b)]
        lines = PAGE.splitlines()
        assert not any(all(re.search(p, line) for p in percent) for line in lines), (a, b)
    comet = on_turf.drawing()["comet"]
    assert (comet["widths"], comet["alphas"], comet["under"], comet["under_share"],
            comet["ahead"]) == (style.COMET_M, style.COMET_ALPHA, style.UNDER_M,
                                style.UNDER_SHARE, style.AHEAD_ALPHA)
    assert "D.drawing.comet" in PAGE


def test_the_page_glows_on_the_black_pitch_alone():
    """The bloom starts off and only the look of the pitch switches it, on the 3D's black one."""
    assert re.findall(r"bloom\.enabled\s*=\s*(\w+)", PAGE) == ["false", "night"]
    assert 'night = !BOARD.on && name === "black"' in PAGE


@requires_data
def test_no_file_of_the_package_names_a_match_a_player_or_a_competition():
    """Over every text file under src/trackviz: no match's id, no competition's name, no team's
    name or short name, and no player's id, full name, short name or surname of six letters or
    more, as the match sheets give them, each as a whole word; a surname followed by "et al", "&",
    "and" or a year is a paper's author, Kennedy et al. 2016 say, and not a player."""
    from trackviz.io import skillcorner as sc
    words, surnames = set(), set()
    for m in sc.match_ids():
        sheet = sc.read_match(m).sheet
        words |= {str(m), sheet["competition_edition"]["competition"]["name"]}
        words |= {sheet[f"{side}_team"][k] for side in ("home", "away")
                  for k in ("name", "short_name")}
        for p in sheet["players"]:
            words |= {str(p["id"]), p["short_name"], f"{p['first_name']} {p['last_name']}"}
            surnames |= {p["last_name"]} if len(p["last_name"]) >= 6 else set()
    cited = r"(?!\s+(?:et al|&|and\s|\(?\d{4}))"
    pattern = re.compile("|".join([rf"(?<!\w){re.escape(w)}(?!\w)" for w in sorted(words)]
                                  + [rf"(?<!\w){re.escape(w)}(?!\w){cited}"
                                     for w in sorted(surnames - words)]))
    found = {f"{f.relative_to(SRC)}: {hit.group()}"
             for f in SRC.rglob("*") if f.suffix in (".py", ".html", ".toml", ".txt")
             for hit in pattern.finditer(f.read_text(errors="ignore"))}
    assert not found, sorted(found)


class Every(layers.Layer):
    """One output of each type on a frame of three players, whose values the test knows."""

    name, citation, licence, verdict, provenance, recomputes = (
        "every", "a test", "MIT", "IMPLEMENT", "derived", True)

    def compute(self, ctx):
        f = int(ctx.frame["frame_id"])
        values = np.array([[0.0, 0.5, np.nan], [1.0, 0.25, 0.75]]) + 0.1 * f
        return (Surface(x=np.array([0.0, 2.0, 4.0]), y=np.array([-1.0, 1.0]), values=values,
                        style="space", floor=0.3),
                PerPair(pairs=pd.DataFrame({"from_id": [10], "to_id": [30], "value": [0.5],
                                            "strength": [0.8], "edge": ["accent|pressure"]}),
                        style="options", key={"Half": 0.5}),
                PerPlayer(values=pd.Series({20: True}), style="pressure"),
                PerPlayer(values=pd.Series({10: 1.0, 30: 4.0}), style="vision", vmax=4.0,
                          key={"Half": 2.0}),
                Paths(points=pd.DataFrame({"player_id": 30, "frame_id": [f - 1, f, f + 1],
                                           "x": [1.0, 2.0, 3.0], "y": 0.5, "vx": [np.nan, 2.0,
                                                                                  np.nan],
                                           "vy": [np.nan, 0.0, np.nan]}), style="runs"),
                Marks(marks=(Mark("line", np.array([[0.0, -34.0], [0.0, 34.0]]), text="A line"),
                             Mark("point", np.array([[3.0, 4.0]]), glyph="star", team="away")),
                      style="line_breaks"),
                PerFrame(value=1.5 + f, vmax=10.0, unit="s"))


def _frame(f):
    players = pd.DataFrame({"frame_id": f, "player_id": [10, 20, 30], "team": ["home", "home",
                                                                              "away"],
                            "x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.5]})
    return layers.Context(MATCH, pd.Series({"frame_id": f, "period": 1, "ball_x": 0.0,
                                            "ball_y": 0.0, "ball_z": 0.1}), players)


def test_each_output_type_is_packed_as_the_2d_renderers_draw_it():
    """A field's cells as levels of its table, its floor where the figure puts it and no value as
    MISSING; a lane's width and opacity as viz.per_pair's, its two edges; a boolean ring
    RING_W_M wide and a number's as viz.per_player widens it, its key too; a path's points in
    centimetres
    with its head and velocity; a line's points and a star's outline, each with its team for the
    panel's choice of whom to draw for, carried to the next frame where they are the same marks;
    a value per frame; and the layer in the group of its first output's type, with whether it is
    drawn whole whoever is chosen."""
    (row,), arrays = on_turf.export([_frame(0), _frame(1)], [Every()], [10, 20, 30], {})
    field, lanes, ring, number, path, marks, curve = row["outputs"]
    assert row["group"] == "turf" and [o["type"] for o in row["outputs"]] == [
        "Surface", "PerPair", "PerPlayer", "PerPlayer", "Paths", "Marks", "PerFrame"]
    assert row["whole"] is False

    class Whole(Every):
        name, whole = "whole", True
    assert on_turf.export([_frame(0)], [Whole()], [10, 20, 30], {})[0][0]["whole"] is True
    assert field["frames"][0] == {"grid": [0.0, 2.0, 3, -1.0, 2.0, 2], "at": 0}
    assert field["frames"][1]["at"] == 6 and len(field["table"][0]) == 256
    low = -0.3 / 0.7
    level = np.rint(np.clip((np.array([0.0, 0.5, 1.0, 0.25, 0.75]) - low) / (1 - low), 0, 1)
                    * on_turf.LEVELS)
    first = arrays[field["array"]][:6]
    assert first[2] == on_turf.MISSING and first[[0, 1, 3, 4, 5]].tolist() == level.tolist()
    (lane,) = lanes["frames"][0]
    assert lane[:2] == [0, 2] and lane[2] == pytest.approx(float(per_pair.width(0.5)), abs=1e-3)
    assert lane[3] == pytest.approx(per_pair.ALPHA[0] + per_pair.ALPHA[1] * 0.8, abs=1e-3)
    assert [lanes["colours"][e] for e in lane[4:]] == [style.palette()[r] for r in ("accent",
                                                                                     "pressure")]
    assert lanes["key"] == {"Half": pytest.approx(float(per_pair.width(0.5)), abs=1e-3)}
    assert ring["frames"][0] == {"rings": [[1, per_player.RING_W_M]], "words": []}
    widths = per_player.widths(np.array([1.0, 4.0]), 4.0)
    assert number["frames"][0]["rings"] == [[0, pytest.approx(widths[0], abs=1e-3)],
                                             [2, pytest.approx(widths[1], abs=1e-3)]]
    assert ring["key"] == {} and number["key"] == {
        "Half": pytest.approx(float(per_player.widths(np.array([2.0]), 4.0)[0]), abs=1e-3)}
    (trail,) = path["frames"][0]
    assert trail[0] == 2 and trail[2] == [100, 50, 200, 50, 300, 50] and trail[3] == 1
    assert trail[4] == [2.0, 0.0]
    line, star = marks["frames"][0]
    assert marks["carry"] == [True, False]
    assert on_turf.KINDS[line[0]] == "line" and line[2] == [0, -3400, 0, 3400]
    assert on_turf.KINDS[star[0]] == "star" and len(star[2]) == 20
    assert line[4] is None and star[4] == "away"
    assert curve["frames"] == [1.5, 2.5] and curve["vmax"] == 10.0


class Late(layers.Layer):
    """Nothing on frame 0, as with the ball out of play, and lanes from frame 1, or never."""

    name, citation, licence, verdict, provenance, recomputes = (
        "late", "a test", "MIT", "IMPLEMENT", "derived", True)

    def __init__(self, first=1):
        self.first = first

    def title(self, ctx):
        return "Lanes" if ctx.frame["frame_id"] >= self.first else "No lanes: out of play"

    def compute(self, ctx):
        none = pd.DataFrame({k: pd.Series(dtype=float) for k in ("from_id", "to_id", "value")})
        if ctx.frame["frame_id"] < self.first:
            return Marks(marks=(), style="vision"), PerPair(pairs=none, style="options")
        return (PerPair(pairs=pd.DataFrame({"from_id": [10], "to_id": [30], "value": [0.5]}),
                        style="options", key={"Half": 0.5}),
                PerFrame(value=float(ctx.frame["frame_id"]), vmax=10.0))


def test_a_window_that_starts_with_nothing_drawn_reads_its_layer_off_a_frame_that_draws():
    """Over frames 0 and 1 of a layer that draws from frame 1, the title is frame 1's, the key is
    the lanes' and not the empty output's, the group is the players' and not the empty marks',
    and frame 0 is None; a layer that draws on neither frame keeps the title that says why."""
    frames = [_frame(0), _frame(1)]
    (row,), _ = on_turf.export(frames, [Late()], [10, 20, 30], {})
    lanes, curve = row["outputs"]
    assert (row["title"], row["group"]) == ("Lanes", "players")
    assert list(lanes["key"]) == ["Half"] and lanes["frames"][0] is None
    assert len(lanes["frames"][1]) == 1 and curve["frames"] == [None, 1.0]
    (never,), _ = on_turf.export(frames, [Late(9)], [10, 20, 30], {})
    assert never["title"] == "No lanes: out of play"


def test_the_panel_says_every_layer_of_the_package_once_in_a_line_a_coach_reads():
    """PANEL holds the page's own five and every layer it draws by output type, each with a theme,
    a name no other has and one or two short sentences with no colon or semicolon; a page built
    with one layer lists that one and its own five; and a plugin's, which it does not hold, is
    left to the page."""
    shipped = {n for n, cls in layers.available().items() if cls.__module__.startswith("trackviz.")}
    assert set(on_turf.PANEL) == {on_turf.NATIVE.get(n, n) for n in shipped
                                  if n in on_turf.NATIVE or n in on_turf.default()}
    labels = [s.label for s in on_turf.PANEL.values()]
    assert len(set(labels)) == len(labels)
    for n, s in on_turf.PANEL.items():
        assert len(s.line) <= 120 and s.line.endswith(".") and not re.search("[;:—]", s.line), n
    one = on_turf.panel(["block", "a_plugin_s"])
    assert [p["name"] for p in one] == ["options", "vision", "runs", "press", "offside", "block"]


def test_a_window_s_binary_reads_back_as_it_was_packed():
    """Arrays with time first, their changes in planes or raw bytes, the rotations' smallest three,
    and the header's meta and extra, through gzip."""
    from trackviz import rotations
    rng = np.random.default_rng(0)
    q = rng.normal(size=(4, 2, 3, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    arrays = {"shift": rng.integers(-2 ** 20, 2 ** 20, (4, 2, 3)).astype(np.int32),
              "measured": rng.integers(0, 2, (4, 2)).astype(np.uint8),
              "levels": rng.integers(0, 256, 13).astype(np.uint8)}
    blob = pack.encode({"n": 1}, arrays, rotations.pack(q), {"layers": [{"name": "x"}]})
    meta, back, turned, extra = pack.decode(blob)
    assert meta == {"n": 1} and extra == {"layers": [{"name": "x"}]}
    for k, a in arrays.items():
        assert np.array_equal(back[k], a), k
    assert np.abs(np.abs((turned * q).sum(-1)) - 1).max() < 1e-5


def test_a_window_s_binary_holds_what_reading_the_offside_again_with_a_player_moved_takes():
    """Six players over 21 tracked frames, a pass by player 3 held to player 2's touch. On a
    frame in flight and on a live one, an attacker goes past the line, the second-last defender
    up the pitch, and the one who played the ball past everyone. Read off the binary alone (each
    body's extent, carried with him, the ball, the way of the attack and who played it last) the
    line is `offside.positions`'s on the same players to the centimetre the extents are rounded
    to, and the same players are past it, never the one who played the ball."""
    pytest.importorskip("mhr")                           # the page's module builds avatars
    from types import SimpleNamespace

    from trackviz import offside, rotations
    from trackviz.viewer import Window, data, page
    rng, ids = np.random.default_rng(3), [1, 2, 3, 11, 12, 13]
    team = np.array(["home"] * 3 + ["away"] * 3)
    roster = pd.DataFrame({"player_id": ids, "team": team, "team_id": [10] * 3 + [20] * 3,
                           "position": ["GK", "CF", "CM", "GK", "CB", "CB"]})
    match = Match(1, 105.0, 68.0, ("left_to_right",), {"home": 10, "away": 20}, roster, {})
    w = Window(1, 0, 20)
    x0 = np.array([-40.0, 20.0, 5.0, 45.0, 25.0, 18.0])
    xy = np.stack([np.tile(x0, (21, 1)) + np.linspace(0, 2, 21)[:, None],
                   np.tile(np.arange(6.0), (21, 1))], -1)
    tracked = data.at_pose(xy, w)
    extent = tracked[..., :1] + np.stack([-rng.uniform(0.2, 0.6, (w.p, 6)),
                                          rng.uniform(0.2, 0.6, (w.p, 6))], -1)
    points = np.stack([np.stack([e, tracked[..., 1], np.ones_like(e)], -1)
                       for e in (extent[..., 0], extent[..., 1])], 2)
    ball = np.c_[np.linspace(6, 22, w.p), np.zeros(w.p), np.full(w.p, 0.11)]
    met = [(5, 2, "receive"), (15, 2, "pass"), (35, 1, "receive")]
    ph = pd.DataFrame({"frame_start": [0], "frame_end": [20]})
    pp = pd.DataFrame({"start_type": ["pass_reception"], "frame_start": [2], "player_id": [3]})
    fr = pd.DataFrame({"frame_id": np.arange(21), "period": 1, "clock_s": np.arange(21) / 10})
    off = data.offside_layer(fr, ids, match, ph, ball, tracked, extent, points,
                             np.ones((w.p, 6), bool), met, w, pp)
    assert off["played"][:5] == [-1] * 5 and set(off["played"][5:35]) == {2}
    assert set(off["played"][35:]) == {1} and off["held"][25] == "pass"
    motion = SimpleNamespace(rotation=np.tile([0.0, 0.0, 0.0, 1.0], (w.p * 6, 2, 1)),
                             shift=np.zeros((w.p * 6, 3)), lift=np.zeros(w.p * 6),
                             proportions=np.zeros((w.p * 6, 2)))
    win = {"frames": fr, "order": ids, "xy": xy, "speed": np.zeros((w.p, 6)), "motion": motion,
           "measured": np.ones((w.p, 6), bool), "avatar": None, "extent": extent, "ball": ball,
           "correctives": np.zeros((w.p, 6, 4), np.int8), "corrective_scale": np.ones(4),
           "flights": [], "touches": met, "kicks": [], "contacts": [], "events": [], "goals": [],
           "on_flight": np.zeros(w.p, bool), "offside": off}
    ctx = SimpleNamespace(match=match, lays=[], turf=None, kits={}, rests=[], search=None)
    _, blob, _, _ = page.window_blob(ctx, 0, 20, 0, 20, 20, 0, win=win)
    _, held, _, extra = pack.decode(blob)
    assert held["extent"].shape == (w.p, 6, 2) and rotations.BITS == 12
    law, flagged = extra["offside"], 0
    for k in (25, 45):
        for moved in ({1: 12.0}, {4: -9.0}, {2: 30.0}, {1: 3.0, 4: -6.0, 5: -6.0}):
            dx = np.array([moved.get(i, 0.0) for i in range(6)])
            s, me = law["attack"][k], law["played"][k]
            low, high = held["extent"][k].T / 100
            along = np.where(s > 0, high, -low) + s * dx
            mine = team == team[me]
            line = max(np.sort(along[~mine])[-2],
                       s * held["ball"][k, 0] / 1000 + offside.BALL_RADIUS_M, 0.0)
            past = {i for i in np.flatnonzero(mine) if i != me and along[i] > line}
            want = offside.positions(
                pd.DataFrame({"frame_id": [k], "ball_x": [ball[k, 0]], "ball_poss_team_id":
                              pd.array([10], "Int64"), "ball_poss_player_id":
                              pd.array([ids[me]], "Int64")}),
                pd.DataFrame({"frame_id": k, "period": 1, "player_id": ids, "team": team,
                              "x": tracked[k, :, 0] + dx, "x_min": extent[k, :, 0] + dx,
                              "x_max": extent[k, :, 1] + dx}), match)
            assert s * line == pytest.approx(want["line_x"].iloc[0], abs=0.0051)
            assert past == set(np.flatnonzero(want["offside"].to_numpy()).tolist())
            flagged += len(past)
    assert flagged > 2


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


def _install_xregain(tmp_path, monkeypatch):
    from test_layers import _install_xregain as install
    install(tmp_path, monkeypatch)


@requires_data
def test_a_plugin_s_layer_is_packed_for_the_page_through_its_entry_point(scene, tmp_path,
                                                                        monkeypatch):
    """The toy xRegain of tests/plugins/xregain, found by its entry point, at the counter-press of
    frame 4511 of 1996435: its ghost positions as tiles in their colours, the ideal one a star's
    outline and the presser's ring, in the turf's group, with no line of the page naming it; and
    pitch control and the defensive lines through the same export, a field on the turf and lines
    among the lines."""
    pytest.importorskip("unravel")
    pytest.importorskip("databallpy")                    # pitch control's
    _install_xregain(tmp_path, monkeypatch)
    from trackviz import kitcolours
    from trackviz.viewer import PALETTE
    kits = kitcolours.match_kits(scene.match.sheet, style.avoid(PALETTE))
    contexts = [scene.at(4511), scene.at(4512)]
    order = sorted(contexts[0].players["player_id"])
    (row,), _ = on_turf.export(contexts, [layers.get("xregain")], order, kits)
    tiles, star, ring = row["outputs"]
    assert row["group"] == "turf" and (tiles["type"], star["type"], ring["type"]) == (
        "Surface", "Marks", "PerPlayer")
    assert tiles["frames"][0] and len(tiles["tiles"][0]) == 257
    assert on_turf.KINDS[star["frames"][0][0][0]] == "star" and len(ring["frames"][0]["rings"]) == 1
    assert "xregain" not in PAGE.lower()
    rows, arrays = on_turf.export(contexts, [layers.get("pitch_control"),
                                             layers.get("defensive_lines")], order, kits)
    assert [(r["name"], r["group"], r["outputs"][0]["type"]) for r in rows] == [
        ("pitch_control", "turf", "Surface"), ("defensive_lines", "lines", "Marks")]
    nx, ny = (round(s) + 1 for s in (scene.match.pitch_length, scene.match.pitch_width))
    assert arrays[rows[0]["outputs"][0]["array"]].size == 2 * nx * ny


@requires_data
def test_the_page_runs_obso_on_the_package_s_xg_named_in_its_credit(scene):
    """OBSO draws nothing without an xG and the page cannot be given one, so the page runs it on
    the package's location xG, which its credit names, and its field on frame 28163 of 1996435 is
    not all 0; the layer's own default keeps the user's xG, and every other layer its defaults."""
    pytest.importorskip("databallpy")
    obso, control = on_turf.built(["obso", "pitch_control"])
    assert obso.xg is not None and obso.credit().endswith("trackviz's location xG")
    assert layers.get("obso").credit().endswith("the user's xG")
    assert type(control) is type(layers.get("pitch_control"))
    (out,) = layers.run(obso, scene.at(28163))
    assert np.nanmax(out.values) > 0


@requires_data
def test_a_provider_s_filter_travels_with_the_ids_it_keeps_in_the_frames(scene):
    """Each filter offered on the clip keeps events of its own type that it selects over the whole
    match and that fall on the clip's frames."""
    pytest.importorskip("torch")                         # the page's module builds avatars
    from trackviz import presets
    from trackviz.io import skillcorner as sc
    from trackviz.viewer import page
    ctx = page.MatchContext(scene.match, sc.read_events(1996435), sc.read_phases(1996435),
                            None, None, None, None, [], None)
    offered = page.provider_filters(ctx, 28130, 28206)
    assert offered
    e = scene.events.set_index("event_id")
    for p in offered:
        chosen = presets.get(p["name"]).select(scene.events)
        assert set(p["ids"]) <= set(chosen.astype(str))
        for i in p["ids"]:
            assert e.at[i, "event_type"] == p["type"]
            assert e.at[i, "frame_end"] >= 28130 and e.at[i, "frame_start"] <= 28206


@requires_data
def test_the_lists_of_clips_hold_every_event_of_the_match_the_page_can_show(scene):
    """1996435 cut into its windows: each event is in the index once, on its second of the page's
    clock, with its players, or counted by type and kind where the tracking has no player on its
    first frame, 7 passes and a shot; and a page of one clip lists only the events that start in
    it and leaves none out."""
    pytest.importorskip("mhr")                           # the page's module builds avatars
    from trackviz import cache
    from trackviz.io import skillcorner as sc
    from trackviz.viewer import page
    frames, players = cache.load(1996435, "frames"), cache.load(1996435)
    ctx = page.MatchContext(scene.match, sc.read_events(1996435), sc.read_phases(1996435), frames,
                            players, None, None, [], None)
    metas, t = [], 0.0
    for s, e, _, be, run_end in page.windows(page.runs(frames, players)):
        end = min(e + 1, run_end)
        metas.append({"f0": s, "end": end, "frames": min(e + 1, be) - s + 1, "t0": round(t, 2)})
        t += (end - s) / sc.FPS
    ids = sorted(int(p) for p in players.player_id.unique())
    out = page.event_list(ctx, metas, ids)
    rows = pd.DataFrame(out["rows"], columns=out["columns"]).set_index("id")
    e = ctx.events.assign(id=ctx.events.event_id.astype(str)).set_index("id")
    gone = e.drop(rows.index)
    assert rows.index.is_unique and not set(gone.frame_start) & set(players.frame_id)
    assert {(out["types"][a], out["kinds"][b]): n for a, b, n in out["missing"]} == {
        ("player_possession", "pass"): 7, ("player_possession", "shot"): 1}
    assert len(gone) == 8
    e = e.loc[rows.index]
    assert [out["types"][i] for i in rows.type] == e.event_type.tolist()
    assert [ids[i] for i in rows.player] == e.player_id.astype(int).tolist()
    run = rows[e.event_type == "off_ball_run"]
    assert ([ids[i] for i in run.other]
            == e.loc[run.index, "player_in_possession_id"].astype(int).tolist())
    press = rows[e.event_type == "on_ball_engagement"]
    assert ([ids[i] for i in press.other]
            == e.loc[press.index, "player_targeted_id"].astype(int).tolist())
    assert rows.t.is_monotonic_increasing
    assert rows.t.to_numpy() == pytest.approx(
        [page.to_time(metas, int(f)) for f in e.frame_start], abs=0.051)
    clip = page.event_list(ctx, [{"f0": 28130, "end": 28206, "frames": 77, "t0": 0.0}], ids)
    assert len(clip["rows"]) == e.frame_start.between(28130, 28206).sum() and not clip["missing"]


@requires_data
def test_the_frames_a_whole_match_draws_all_carry_the_ball():
    """The runs a whole match is built from leave out the frames the tracking has no player on,
    and in every match with pose the tracking has the ball on each frame they keep."""
    pytest.importorskip("mhr")                           # the page's module builds avatars
    from trackviz import cache, pose
    from trackviz.viewer import page
    for m in pose.matches():
        frames, players = cache.load(m, "frames"), cache.load(m)
        ball = frames.set_index("frame_id")[["ball_x", "ball_y", "ball_z"]]
        kept = np.concatenate([np.arange(a, b + 1) for a, b in page.runs(frames, players)])
        assert ball.loc[kept].notna().all().all(), m


@requires_data
def test_each_goal_s_ball_rests_in_the_net_from_the_goal_mouth_to_the_kick_off(scene):
    """1996435's five goals: each ball starts its way into the goal on the frame its shot is
    furthest along within the second after the goal, 8 to 10 frames on, and rests a metre past
    the goal line, between the posts and on the turf, until the tracking loses the ball, not on
    the frames the scoring phase runs on past the goal."""
    pytest.importorskip("mhr")
    from trackviz import phases
    from trackviz.io import skillcorner as sc
    from trackviz.viewer import page
    lookup, _ = phases.frame_lookup(sc.read_phases(1996435))
    rests = page.rests(scene.match, scene.frames, sc.read_phases(1996435), scene.marks)
    goals = scene.marks[scene.marks.kind == "goal"].frame_start.astype(int).tolist()
    assert [r[0] for r in rests] == goals and len(goals) == 5
    half = scene.match.pitch_length / 2
    for goal, arrive, kick, (x, y, z) in rests:
        assert 8 <= arrive - goal <= 10 and lookup[goal + 1] >= 0
        # the tracking loses the celebration before play restarts, and comes back with the ball
        # on the centre spot: the one in the goal is let go there
        ball = scene.frames.ball_x
        assert ball.loc[arrive:kick - 1].notna().all() and np.isnan(ball.loc[kick])
        assert abs(x) == pytest.approx(half + page.REST_BEHIND_M)
        assert abs(y) <= page.REST_Y_M and z == pytest.approx(0.11)
        assert np.sign(x) == np.sign(scene.frames.loc[arrive, "ball_x"])


@requires_data
def test_an_annealing_s_search_travels_as_its_best_steps_with_each_moved_player(scene):
    """The frame the search started from with nobody moved, then each step that found a new best,
    the players it has moved where Suggestion.at puts them, the objective on the frame as it was
    and at that step; the searches that move some players alone, by their slots; and the
    objective's layer on every one of those frames, the steps' and then theirs."""
    pytest.importorskip("databallpy")
    from trackviz import annealing
    from trackviz.viewer import page
    s = annealing.suggest(scene.at(28163), "danger", iterations=40)
    order = sorted(scene.at(28163).players["player_id"])
    mover = next(int(p) for p in s.at(10 ** 9).moved)
    alone = [annealing.Apart((mover,), {mover: (-30.0, 4.0)}, s.notes(words="Now"), 1.0),
             annealing.Apart((order[0], mover), {}, s.notes(words="Now"), -np.inf)]
    data, arrays = page.search_data(s, 33, order, {}, alone)
    best = sorted({int(k) for k in s.steps.loc[s.steps["best"], "iteration"]})
    assert [st["k"] for st in data["steps"]] == [0, *best] and data["steps"][0]["moved"] == []
    last = s.at(best[-1]).players.set_index("player_id")
    for slot, x, y in data["steps"][-1]["moved"]:
        assert (x, y) == pytest.approx(tuple(last.loc[order[slot], ["x", "y"]]), abs=1e-3)
    (row,) = data["layers"]
    assert len(row["outputs"][0]["frames"]) == len(best) + 3 and data["frame"] == 33
    one, none = data["sets"]
    assert one["who"] == [order.index(mover)] and one["moved"] == [[one["who"][0], -30.0, 4.0]]
    assert (one["at"], none["at"], none["moved"]) == (len(best) + 1, len(best) + 2, [])
    assert [w for w, _ in one["notes"][0][1]] == ["Frame as it was", "Now"]
    assert data["steps"][-1]["notes"][0][0] == s.objectives[0].words


def test_a_body_eased_across_the_join_of_two_windows_is_set_down_on_the_turf_again():
    """One window builds a body standing and the next one builds it leaning 60 degrees forward,
    each on the turf. Over the join's frames the page eases from one build to the other: mixed
    alone, rotations and roots, the body's lowest boot point comes to stand over a centimetre
    off the turf, and eased by `page.join` it rests on it on every frame."""
    pytest.importorskip("mhr")
    from trackviz import avatar, rotations
    from trackviz.viewer import page
    av, k = avatar.Avatar.build(), page.JOIN_P

    def built(lean: float) -> avatar.Motion:
        rotation = np.tile([0.0, 0.0, 0.0, 1.0], (k, len(avatar.BONES), 1))
        rotation[:, 0] = [np.sin(lean / 2), 0.0, 0.0, np.cos(lean / 2)]
        return av.ground(avatar.Motion(rotations.unpack(rotations.pack(rotation)), np.zeros((k, 3)),
                                       np.zeros((k, len(avatar.PROPORTIONS))), np.ones(k, bool),
                                       lift=np.zeros(k)))

    earlier, later = built(0.0), built(np.radians(60))
    before = {"rot": earlier.rotation[:, None], "shift": earlier.shift[:, None],
              "lift": np.zeros((k, 1))}
    rot, shift = page.join(av, later, 1, before)
    u = page.ease(k)[:, None]

    def low(roots: np.ndarray) -> np.ndarray:
        mixed = avatar.Motion(rot[:, 0], roots, later.proportions, later.measured)
        return av.skin(mixed, boots=True)[..., 2].amin(1).cpu().numpy()

    assert np.abs(low(earlier.shift * (1 - u) + later.shift * u)).max() > 0.01
    assert np.abs(low(shift[:, 0])).max() < 1e-3


def test_a_touch_says_how_the_provider_marks_it_played():
    """A possession's start and its end in a pass, a shot or a clearance are touches; one the
    provider marks as a header is a "header", a goalkeeper's that ends in a pass by hand a
    "hand", at both, and a touch outside the window is not the window's."""
    pytest.importorskip("mhr")
    from trackviz.viewer import Window
    from trackviz.viewer.data import kicks_of, touches
    pp = pd.DataFrame({"player_id": [7, 8, 9, 7], "frame_start": [10, 30, 50, 95],
                       "frame_end": [20, 40, 60, 120], "end_type": ["pass", "pass", "foul", "shot"],
                       "is_header": [True, False, False, False],
                       "hand_pass": [False, True, None, False]})
    w = Window(0, 0, 100)
    assert touches(pp, {7: 0, 8: 1, 9: 2}, w) == [
        (0, 10, "receive", "header"), (1, 30, "receive", "hand"), (2, 50, "receive", ""),
        (0, 95, "receive", ""), (0, 20, "pass", "header"), (1, 40, "pass", "hand")]
    assert kicks_of(touches(pp, {7: 0, 8: 1, 9: 2}, w), w) == [(0, 50), (1, 100)]


def _stood(at: np.ndarray, pose_frames: int):
    """Bodies that stand still at `at` (N, 2) for `ball_as_drawn`: a trunk 30 cm wide up to 1.5 m,
    a head 20 cm wide centred at 1.65 m and two boots on the turf, 10 cm either side."""
    from trackviz.viewer.data import Bodies
    turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    trunk = np.concatenate([np.c_[0.15 * ring, np.full(16, z)] for z in np.linspace(0.1, 1.5, 15)])
    head = np.concatenate([np.c_[0.10 * np.cos(u) * ring, np.full(16, 1.65 + 0.10 * np.sin(u))]
                           for u in np.linspace(-np.pi / 2, np.pi / 2, 7)])
    boot = np.array([[x, y, z] for x in (-0.12, 0.0, 0.12) for y in (-0.04, 0.04)
                     for z in (0.0, 0.08)])
    boots = np.r_[boot + [0.0, 0.10, 0.0], boot + [0.0, -0.10, 0.0]]
    place, whole = np.c_[at, np.zeros(len(at))], np.r_[trunk, head, boots]
    return Bodies(np.tile(at, (pose_frames, 1, 1)),
                  np.tile(boots[None] + place[:, None], (pose_frames, 1, 1, 1)), len(boot),
                  np.tile(head[None] + place[:, None], (pose_frames, 1, 1, 1)),
                  lambda frames, slots, step=1: whole + place[np.asarray(slots, int)][:, None])


def _drawn(track: np.ndarray, touched: list, at: list, measured: bool = True,
           thin: np.ndarray | None = None):
    """`ball_as_drawn` over 41 tracked frames with the ball in play, a body standing at each of
    `at` and one more far from the ball, every one fitted to the pose or, with `measured` off,
    none; and the bodies. `thin` (M, 3) is a part of the last body of `at` that only a reading
    of its whole skin shows, every vertex and not every sixth."""
    pytest.importorskip("mhr")                           # the viewer's data module builds avatars
    from trackviz.viewer import Window
    from trackviz.viewer.data import at_pose, ball_as_drawn
    w = Window(0, 0, 40)
    bodies = _stood(np.array([*at, [30.0, 0.0]]), w.p)
    if thin is not None:
        coarse = bodies.points

        def points(frames, slots, step=6):
            body = coarse(frames, slots)
            his = (np.asarray(slots, int) == len(at) - 1)[:, None, None]
            whole = np.concatenate([body, np.where(his, thin, body[:, :1])], 1)
            return whole if step == 1 else body
        bodies = bodies._replace(points=points)
    bodies = bodies._replace(measured=np.full(bodies.roots.shape[:2], measured))
    tracked = at_pose(np.tile(bodies.roots[0], (41, 1, 1)), w)
    return (*ball_as_drawn(track, tracked, touched, [], w, np.ones(w.p, bool), bodies), bodies)


def _turned(before: list, at: list, after: list) -> np.ndarray:
    """A tracked ball, 41 frames at 10 fps, that comes at `before` to `at` on frame 20 and leaves
    at `after`."""
    t = (np.arange(41) - 20)[:, None] / 10
    return np.array(at) + np.where(t < 0, t * np.array(before), t * np.array(after))


def test_a_header_of_the_events_sits_on_the_head_and_the_ball_comes_off_it():
    """What the first window of a whole match drew 6.9 m under the tracking: a kick the provider
    marks as a header was set against a boot. It sits on the head, the ball leaves it on the
    side its velocity changes towards and never enters the body it comes off."""
    from trackviz.offside import BALL_RADIUS_M
    track = _turned([8.0, 0.0, -3.0], [-0.2, 0.0, 1.9], [-7.0, 2.0, 3.0])
    drawn, _, flights, contacts, on_flight, bodies = _drawn(
        track, [(0, 20, "pass", "header")], [[0.0, 0.0]])
    (c, slot, part), = contacts
    assert (slot, part) == (0, "head") and abs(c - 50) <= 5 and on_flight.all()
    head = bodies.heads[c, 0]
    near = head[np.linalg.norm(head - drawn[c], axis=1).argmin()]
    assert np.linalg.norm(drawn[c] - near) == pytest.approx(BALL_RADIUS_M, abs=0.02)
    comes, goes = {b: f for _, b, f in flights}, {a: f for a, _, f in flights}
    change = goes[c].v_out[0] - comes[c].v_in[-1]
    assert np.linalg.norm(change) > 5 and change @ (drawn[c] - near) > 0
    whole = bodies.points([0], [0])[0]
    assert min(np.linalg.norm(whole - p, axis=1).min() for p in drawn) > BALL_RADIUS_M - 0.005


def test_a_kick_with_the_ball_on_the_turf_sits_on_a_boot():
    track = _turned([6.0, 0.0, 0.0], [-0.3, 0.1, 0.11], [-9.0, 3.0, 0.0])
    _, met, _, contacts, _, _ = _drawn(track, [(0, 20, "pass", "")], [[0.0, 0.0]])
    assert [(s, part) for _, s, part in contacts] == [(0, "boot")]
    assert [(s, kind) for _, s, kind in met] == [(0, "pass")]


def test_a_kick_by_a_body_with_no_pose_is_met_on_its_event_s_own_frame():
    """A body that stands still swings no boot, and the fastest one is the first frame of the
    search, 5 pose frames before the event. Fitted to the pose, that is the frame the kick is
    met on; with no pose, his boots a lent stride's, it is the event's own frame, 50."""
    track = _turned([6.0, 0.0, 0.0], [-0.3, 0.1, 0.11], [-9.0, 3.0, 0.0])
    touched = [(0, 20, "pass", "")]
    assert [c for c, _, _ in _drawn(track, touched, [[0.0, 0.0]])[3]] == [45]
    assert [c for c, _, _ in _drawn(track, touched, [[0.0, 0.0]], measured=False)[3]] == [50]


def test_a_change_no_event_lists_is_a_contact_of_the_body_within_reach_and_of_none_beyond():
    track = _turned([9.0, 0.0, 0.0], [-0.4, 0.0, 0.11], [-2.0, 8.0, 0.0])
    _, met, _, contacts, _, _ = _drawn(track, [], [[0.0, 0.0]])
    assert [(s, part) for _, s, part in contacts] == [(0, "boot")]
    assert [kind for _, _, kind in met] == ["deflection"]
    assert _drawn(track, [], [[0.0, 6.0]])[3] == []


@pytest.mark.parametrize("aside", [0.6, 3.5])
def test_a_ball_that_rolls_past_a_player_with_nothing_touching_it_never_speeds_up(aside):
    """A ball rolls past a player `aside` of him at some 3 m/s where the events start his
    possession, and the tracking shows no push. Beyond REACH_M it was never his. Within it the
    ball is set against his boot, and the flight that leaves him starts with the rim's speed the
    ball arrived with, rolling: the flights either side show no change of a touch's size, so it
    is no contact either. Both ways the ball rolls on as tracked and nowhere gains speed, where
    a flight that left the boot sliding, as off a struck ball, left 1 m/s faster than it came."""
    pytest.importorskip("mhr")                           # the viewer's data module builds avatars
    from trackviz import ball
    from trackviz.viewer import Window
    from trackviz.viewer.data import at_pose
    track = ball.fly([0.0, aside, 0.11], [9.0, 0.0, 0.0], 4.0).at(np.arange(41) / 10)
    track[:, 0] -= track[20, 0]
    drawn, _, flights, contacts, _, _ = _drawn(track, [(0, 20, "receive", "")], [[0.0, 0.0]])
    assert contacts == []
    off = drawn[:, :2] - at_pose(track, Window(0, 0, 40))[:, :2]
    assert np.linalg.norm(off, axis=1).max() < 0.1
    for _, _, f in flights:
        across = np.linalg.norm(f.velocity(np.linspace(0, f.t[-1], 400))[:, :2], axis=1)
        assert (across - np.minimum.accumulate(across)).max() < 0.05


def test_a_soft_push_the_tracking_shows_stays_a_touch_of_the_boot():
    """A ball rolling at 3 m/s beside a player is pushed on at 4.5 m/s where the events start
    his possession: the tracking shows the push, the flights either side keep it, and the ball
    sits against his boot there."""
    t = (np.arange(41) - 20) / 10
    along = np.where(t < 0, 3.0 * t, 4.5 * t - 0.45 * t ** 2)
    track = np.c_[along, np.full(41, 0.3), np.full(41, 0.11)]
    _, met, _, contacts, _, _ = _drawn(track, [(0, 20, "receive", "")], [[0.0, 0.0]])
    assert [(s, part) for _, s, part in contacts] == [(0, "boot")]
    assert [(s, kind) for _, s, kind in met] == [(0, "receive")]


def test_every_touch_listed_has_its_contact_when_three_players_meet_the_ball_at_once():
    """Three players' kicks fall on one pose frame. Two on a frame go a frame apart, and the
    third, whose next frame is taken too, goes on to the first free one: no touch is listed
    without the contact the ball is drawn on."""
    track = _turned([6.0, 0.0, 0.0], [0.0, 0.3, 0.11], [-9.0, 3.0, 0.0])
    touched = [(slot, 20, "pass", "") for slot in range(3)]
    _, met, _, contacts, _, _ = _drawn(track, touched, [[0.0, 0.0], [0.5, 0.7], [-0.5, 0.7]])
    assert len(met) == 3
    assert {(c, s) for c, s, _ in met} == {(c, s) for c, s, _ in contacts}


def test_a_reception_on_the_window_s_first_frame_sits_against_the_body():
    """The ball lies still beside a player whose possession starts on the window's first frame,
    with no frame before it to say which way it came: it sits against him on the side the
    tracking has it, touching, and not inside his boot."""
    from trackviz.offside import BALL_RADIUS_M
    t = np.arange(41)[:, None] / 10
    track = np.array([0.35, 0.1, 0.11]) + np.maximum(t - 2.0, 0) * [6.0, 0.0, 0.0]
    drawn, _, _, contacts, _, bodies = _drawn(track, [(0, 0, "receive", "")], [[0.0, 0.0]])
    c, slot, part = contacts[0]
    assert (slot, part) == (0, "boot") and c <= 5
    whole = bodies.points([c], [0])[0]
    assert np.linalg.norm(whole - drawn[c], axis=1).min() == pytest.approx(BALL_RADIUS_M, abs=0.02)
    assert drawn[c, 0] > 0


def test_a_flight_keeps_off_a_part_of_a_body_only_its_whole_skin_shows():
    """A pass along the turf whose tracking bows 2 m to one side, which no rolling ball follows:
    the flight runs straighter, a metre off the tracking, where a player the tracked ball never
    comes beside holds out a part too thin for every sixth vertex. Read whole beside the flight
    as fitted, it is fitted round: the ball's centre never comes nearer it than a radius."""
    from trackviz.offside import BALL_RADIUS_M
    s = np.maximum(np.arange(41) - 5, 0) / 10
    track = np.c_[0.3 + 8 * s - 0.6 * s ** 2, 0.1 + 2 * np.sin(np.pi * s / 3.5), np.full(41, 0.11)]
    touched = [(0, 5, "pass", "")]
    spot = _drawn(track, touched, [[0.0, 0.0], [10.0, -30.0]])[0][55]
    turn = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    thin = spot + 0.02 * np.c_[np.cos(turn), np.sin(turn), np.zeros(8)]
    drawn = _drawn(track, touched, [[0.0, 0.0], [spot[0], spot[1] - 1.0]], thin=thin)[0]
    gap = np.linalg.norm(drawn[:, None] - thin[None], axis=-1).min(1)
    assert gap.min() > BALL_RADIUS_M - 0.005


def test_a_ball_a_goalkeeper_plays_by_hand_goes_with_him_between_his_two_touches():
    t = np.arange(41)[:, None] / 10
    hold = np.array([-0.3, 0.0, 1.2])
    track = np.where(t < 1.0, hold + (t - 1.0) * [7.0, 0.0, -1.0],
                     np.where(t < 3.0, hold, hold + (t - 3.0) * [-9.0, 0.0, 4.0]))
    drawn, _, flights, contacts, _, _ = _drawn(
        track, [(0, 10, "receive", "hand"), (0, 30, "pass", "hand")], [[0.0, 0.0]])
    assert [part for _, _, part in contacts] == ["body", "body"]
    (a, _, _), (b, _, _) = contacts
    assert not any(first >= a and last <= b for first, last, _ in flights)
    assert np.ptp(drawn[a:b + 1, :2], axis=0).max() < 0.5


def _keeper(start: str, end: str, hand: bool, x: float = 47.0):
    """A goalkeeper's possession from frame 100 to 150 at `x`, as `holds` reads it, and a match of
    105 by 68 m with him as slot 0."""
    from types import SimpleNamespace
    pp = pd.DataFrame({"player_id": [7], "frame_start": [100], "frame_end": [150],
                       "start_type": [start], "end_type": [end],
                       "hand_pass": pd.array([hand], "boolean")})
    roster = pd.DataFrame({"player_id": [7], "position": ["GK"]})
    return pp, SimpleNamespace(roster=roster, pitch_length=105.0, x=x)


def _height(z, x=47.0):
    frame = np.arange(80, 200)
    return pd.DataFrame({"frame_id": frame, "ball_x": x, "ball_y": 0.0,
                         "ball_z": np.broadcast_to(z, len(frame)).astype(float)})


def test_a_goalkeeper_holds_the_ball_he_wins_in_his_area_and_never_a_team_mate_s_pass():
    """Law 12.2: a ball won inside the area is in his hands from the start, to the throw or till
    he lets it fall to kick it, whatever its tracked height does on the way; a back-pass is at
    his feet; one the tracking keeps on the turf is not held unless he throws it; and one he
    meets on the turf, or outside the area, is picked up when it last leaves the turf inside."""
    pytest.importorskip("mhr")                           # the viewer's data module builds avatars
    from trackviz.viewer import Window
    from trackviz.viewer.data import holds
    w = Window(0, 80, 199)

    def read(start, end, hand, z, x=47.0):
        pp, match = _keeper(start, end, hand)
        return [(a / 2.5 + 80, b / 2.5 + 80, how) for _, a, b, how in
                holds(pp, {7: 0}, w, match, _height(z, x))]
    up = np.where(np.arange(80, 200) < 130, 0.05, 0.9)
    assert read("pass_interception", "pass", True, 0.2) == [(100, 150, "pass")]
    assert read("recovery", "pass", False, 0.9) == [(100, pytest.approx(146, abs=0.3), "drop")]
    assert read("recovery", "unknown", False, 0.9) == [(100, 150, "")]
    assert read("pass_reception", "pass", False, 0.9) == []
    assert read("recovery", "pass", False, 0.2) == []
    assert read("pass_interception", "pass", True, up) == [(130, 150, "pass")]
    out = np.where(np.arange(80, 200) < 120, 30.0, 45.0)
    assert read("recovery", "pass", True, 0.9, out) == [(120, 150, "pass")]


def test_a_held_ball_goes_with_the_hands_and_never_into_the_trunk():
    """Between the hands while they are together and by the nearer one once they part, clear of
    the trunk; and through `ball_as_drawn` on every frame of the stretch, with no touch of a boot
    in it, however low the tracking has the ball."""
    pytest.importorskip("mhr")
    from trackviz.offside import BALL_RADIUS_M
    from trackviz.viewer import Window
    from trackviz.viewer.data import at_pose, ball_as_drawn, in_hands
    frames = np.arange(101)
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    trunk = np.concatenate([np.c_[0.15 * np.cos(turn), 0.15 * np.sin(turn), np.full(24, z)]
                            for z in np.linspace(0.8, 1.5, 36)])
    run = np.c_[0.1 * frames, np.zeros(101), np.zeros(101)]
    wide = np.where(frames < 50, 0.14, 0.45)[:, None]
    palms = np.stack([run + np.c_[np.full(101, 0.4 - 0.4 * (frames >= 50)), side * wide[:, 0],
                                  np.full(101, 1.1)] for side in (1.0, -1.1)], 1)
    body = run[:, None] + trunk
    held = in_hands(palms, body)
    assert np.linalg.norm(held[10:35] - palms[10:35].mean(1), axis=1).max() < 0.02
    assert np.linalg.norm(held[70:, :2] - palms[70:, 0, :2], axis=1).max() < 0.15
    assert np.linalg.norm(body - held[:, None], axis=-1).min() > BALL_RADIUS_M
    assert np.linalg.norm(np.diff(held, axis=0), axis=1).max() < 0.16
    w = Window(0, 0, 40)
    bodies = _stood(np.array([[0.0, 0.0], [30.0, 0.0]]), w.p)._replace(
        grip=lambda f, slot: (np.tile([[[0.35, 0.1, 1.1], [0.35, -0.1, 1.1]]], (len(f), 1, 1)),
                              np.tile(trunk, (len(f), 1, 1))))
    drawn, met, flights, contacts, _ = ball_as_drawn(
        np.tile([0.5, 0.0, 0.2], (41, 1)), at_pose(np.tile(bodies.roots[0], (41, 1, 1)), w),
        [(0, 8, "receive", "hand"), (0, 32, "pass", "hand")], [(0, 20, 80)], w,
        np.ones(w.p, bool), bodies, [(0, 20, 80, "pass")])
    assert np.abs(drawn[20:81] - [0.35, 0.0, 1.1]).max() < 0.02
    assert [(c, k) for c, _, k in met] == [(20, "receive"), (80, "pass")]
    assert not any(a < 80 and b > 20 for a, b, _ in flights) and len(contacts) == 2


def test_a_ball_that_hangs_with_play_stopped_falls_and_one_in_flight_or_beside_someone_stays():
    """`let_fall`: a ball the tracking drifts at 2 m for 3 s comes down as gravity asks, bounces
    and lies there; a real fall, and the same drift with someone beside it, are left alone."""
    from trackviz.ball import let_fall
    from trackviz.offside import BALL_RADIUS_M
    t = np.arange(100) / 25
    drift, alone = np.full(100, 2.0), np.ones(100, bool)
    down = let_fall(drift, alone, 25.0)
    land = np.sqrt(2 * (2.0 - BALL_RADIUS_M) / 9.81)
    assert abs(t[np.argmax(down < 0.2)] - land) < 0.06 and down.max() <= 2.0
    assert down[-1] < 0.3 and down.min() >= BALL_RADIUS_M - 1e-9
    assert np.array_equal(let_fall(drift, ~alone, 25.0), drift)
    thrown = np.maximum(2.0 + 5 * t - 4.905 * t ** 2, BALL_RADIUS_M)
    assert np.abs(let_fall(thrown, alone, 25.0) - thrown).max() < 1e-9


@requires_data
def test_the_layers_in_a_process_of_their_own_come_out_as_in_the_build_s_own(scene):
    """Every layer the page draws by output type, on 12 tracked frames of 1996435 round 28163,
    run in the process a build starts for them beside the fit (`layers.start`): the rows, every
    array and the inputs for a moved frame the same to the bit as `layers.window` gives them in
    the build's own process, and neither the avatar nor MHR imported there (torch is, by
    `import unravel`)."""
    import json
    for extra in ("databallpy", "accessible_space", "unravel"):
        pytest.importorskip(extra)
    from trackviz import kitcolours
    from trackviz.viewer import PALETTE
    kits = kitcolours.match_kits(scene.match.sheet, style.avoid(PALETTE))
    frames, names = range(28158, 28170), on_turf.default()
    order = sorted(scene.at(frames[0]).players["player_id"])
    rows, arrays, inputs = on_turf.window(1996435, frames, on_turf.built(names), order, kits)
    with on_turf.start(names) as process:
        (there, arrays_there, inputs_there), _ = process.submit(on_turf.run, 1996435, frames,
                                                                order, kits).result()
        heavy = process.submit(eval, "[m for m in ('trackviz.avatar', 'mhr') if m in "
                                     "__import__('sys').modules]").result()
    assert json.dumps(there) == json.dumps(rows) and list(arrays_there) == list(arrays)
    assert json.dumps(inputs_there) == json.dumps(inputs)
    for k, a in arrays.items():
        assert arrays_there[k].dtype == a.dtype and arrays_there[k].tobytes() == a.tobytes(), k
    assert heavy == []


def test_the_prototype_s_build_script_starts_no_build_when_the_layers_process_imports_it(
        monkeypatch):
    """The process a build starts for its layers imports the script that started the build as
    its main module, named `__mp_main__`. docs/prototypes/viewer3d/build_match.py imported so
    calls the viewer's command nowhere, where a build started there would run a second time
    beside the first and start its own process while the first was still starting."""
    import runpy
    import sys
    pytest.importorskip("mhr")                           # the page's module builds avatars
    import trackviz.viewer.__main__ as command
    folder = Path(__file__).parent.parent / "docs" / "prototypes" / "viewer3d"
    calls = []
    monkeypatch.setattr(command, "main", lambda argv=None: calls.append(argv))
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setattr(sys, "argv", ["build_match.py", "--clip"])
    runpy.run_path(str(folder / "build_match.py"), run_name="__mp_main__")
    assert calls == []
    runpy.run_path(str(folder / "build_match.py"), run_name="__main__")
    assert len(calls) == 1 and calls[0][:3] == ["1996435", "28130", "28206"]


def test_the_window_check_stops_before_a_longer_build_the_graphics_card_cannot_hold(
        monkeypatch):
    """On a graphics card `page.check` builds the window alone first, frames 560 to 1239 of a
    run from 0 to 2000, and scales its peak on the card by the longer build's 1,200 frames
    against its 680: a peak of 10 GiB asks some 17.6, so on a card of 16 GiB the check stops
    before the longer build, 300 to 1499, and on one of 32 GiB it goes on to build it."""
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")                 # the page's module builds avatars
    from trackviz.viewer import page
    built = []

    class Longer(Exception):
        pass

    def blob(ctx, s, e, bs, be, run_end, number):
        built.append((bs, be))
        if len(built) == 2:
            raise Longer
        return None, b"", None, None

    monkeypatch.setattr(page, "window_blob", blob)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda card: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda card: 10 * 2**30)
    ctx = SimpleNamespace(av=SimpleNamespace(device=torch.device("cuda")))
    for held, stop in ((16, pytest.raises(SystemExit, match="17.6 GiB of the card's 16.0")),
                       (32, pytest.raises(Longer))):
        built.clear()
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda card, gib=held: SimpleNamespace(total_memory=gib * 2**30))
        with stop:
            page.check(ctx, [(0, 2000)])
        assert built == [(560, 1239), (300, 1499)][:1 if held == 16 else 2]
