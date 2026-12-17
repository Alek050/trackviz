"""block.py: the defending block against the provider's definitions. The hull drawn holds exactly
the attackers `recompute.inside_defensive_shape` puts inside, read off the drawn path; the keeper
is in it unless left out; its width and depth are the team's extent, checked against the hull's
own vertices; its team is the phase's; and the provider's lines, the ones asked for, are drawn
only under an organised defence, joining the players `recompute.defensive_lines` puts in each row,
in its order."""
import re

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from conftest import requires_data  # noqa: E402
from trackviz import kitcolours, layers, recompute, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.viz import canvas, marks  # noqa: E402

ROSTER = pd.DataFrame({"player_id": [1, 2, 3, 11, 12, 13, 14],
                       "position": ["CF", "CM", "CB", "GK", "CB", "CB", "CM"]})
SHEET = {"home_team_kit": {"jersey_color": "#60afff", "number_color": "#0000a0"},
         "away_team_kit": {"jersey_color": "#ffff00", "number_color": "#ff0000"}}
MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              ROSTER, SHEET)


def _ctx(phase_team: int | None = 10) -> layers.Context:
    """One frame, home in possession in the phase under way: the away keeper 11 deep at 48 m, his
    defenders between 15 and 30 m."""
    from trackviz.scene import Scene
    players = pd.DataFrame({"frame_id": 5, "period": 1, "player_id": [1, 2, 3, 11, 12, 13, 14],
                            "team": ["home"] * 3 + ["away"] * 4,
                            "x": [20.0, 0.0, -30.0, 48.0, 30.0, 28.0, 15.0],
                            "y": [0.0, 5.0, 0.0, 0.0, -20.0, 22.0, 3.0]})
    frames = pd.DataFrame({"frame_id": [5], "period": 1, "ball_x": 0.0, "ball_y": 0.0,
                           "clock_s": 0.5}).set_index("frame_id", drop=False)
    ph = pd.DataFrame({"frame_start": [0] if phase_team else [9], "frame_end": [9] if phase_team
                       else [20], "team_in_possession_id": [phase_team or 10]})
    events = pd.DataFrame(columns=["event_type", "frame_start", "frame_end", "player_id"])
    return Scene(MATCH, frames, players, events, pd.DataFrame(), ph).at(5)


def _block(ctx, **options) -> layers.Marks:
    (out,) = layers.run(layers.get("block", **options), ctx)
    return out


def _number(out: layers.Marks, word: str) -> int:
    (text,) = [m.text for m in out.marks if m.kind == "label" and m.text.startswith(word)]
    return int(re.search(r"(\d+) m", text).group(1))


def test_the_keeper_is_in_the_shape_and_its_depth_unless_left_out():
    ctx = _ctx()
    out = _block(ctx)
    (hull,) = [m for m in out.marks if m.kind == "polygon"]
    assert hull.team == "away" and 48.0 in hull.xy[:, 0]
    assert _number(out, "Depth") == 33 and _number(out, "Width") == 42
    without = _block(ctx, keeper=False)
    (hull,) = [m for m in without.marks if m.kind == "polygon"]
    assert 48.0 not in hull.xy[:, 0] and _number(without, "Depth") == 15
    assert not [m for m in _block(ctx, extents=False).marks if m.kind != "polygon"]


def test_width_and_depth_are_the_hull_s_own_extent():
    """The second method: the extent of the hull's vertices, which a convex hull shares with the
    points it holds."""
    out = _block(_ctx())
    (hull,) = [m for m in out.marks if m.kind == "polygon"]
    assert _number(out, "Depth") == round(np.ptp(hull.xy[:, 0]))
    assert _number(out, "Width") == round(np.ptp(hull.xy[:, 1]))


def test_a_team_moved_onto_one_line_has_no_shape_and_draws_none():
    """Players moved so the whole team stands on one line, a defence sent back to its goal line
    say, leave a shape with no area, which Qhull refuses: nothing is drawn, as for a team of fewer
    than three, and nothing raises."""
    from trackviz import whatif
    ctx = _ctx()
    lined = whatif.move(ctx, {pid: (52.5, y) for pid, y in ((11, 0.0), (12, -20.0), (13, 22.0),
                                                            (14, 3.0))})
    assert _block(lined).marks == ()


def test_out_of_play_nothing_is_drawn_and_the_title_says_why_and_a_team_can_be_named():
    ctx = _ctx(phase_team=None)
    assert _block(ctx).marks == ()
    assert layers.get("block").title(ctx) == "No defensive block while the ball is out of play"
    named = _block(ctx, team="home")
    assert {m.team for m in named.marks} == {"home"}
    with pytest.raises(ValueError, match="team"):
        layers.get("block", team="defending")


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


@requires_data
def test_the_drawn_hull_holds_exactly_the_attackers_the_definition_puts_inside(scene):
    """On 60 tracked frames in play spread over the match: each attacker inside the drawn polygon's
    path is one the provider's definition (p. 63), recomputed, puts inside, and no other."""
    import matplotlib.pyplot as plt
    c = canvas.canvas(scene.match.pitch_length, scene.match.pitch_width, "x", legend=False)
    kits = kitcolours.match_kits(scene.match.sheet, style.avoid(c.theme.palette))
    keepers = set(scene.match.roster.player_id[scene.match.roster.position == "GK"])
    tracked = np.intersect1d(np.flatnonzero(scene.in_play), scene.players["frame_id"].unique())
    frames = tracked[np.linspace(0, len(tracked) - 1, 60).astype(int)]
    checked, inside = 0, 0
    for f in frames:
        ctx = scene.at(int(f))
        out = _block(ctx)
        polygon = marks.draw(c.ax, out, ctx, kits, c.theme)[0]
        defending = out.marks[0].team
        attacking = "home" if defending == "away" else "away"
        p = ctx.players
        view = recompute.Scene.of(p, attacking, "left_to_right", keepers)
        for pid, x, y in p.loc[p["team"] == attacking, ["player_id", "x", "y"]].to_numpy():
            drawn = polygon.get_path().contains_point((x, y))
            assert drawn == recompute.inside_defensive_shape(view, pid), (f, pid)
            checked, inside = checked + 1, inside + drawn
    plt.close(c.fig)
    # both answers occur, so the agreement is not one side's
    assert len(frames) == 60 and checked == 60 * 11 and 0 < inside < checked


@requires_data
def test_the_block_is_the_phase_s_team_out_of_possession_not_the_tracking_s(scene):
    """At 28183 the tracking already names Adelaide United in possession; the phase under way is
    Sydney FC's, so the block is Adelaide United's."""
    ph = scene.phases
    on = ph[(ph.frame_start <= 28183) & (28183 <= ph.frame_end)].iloc[0]
    assert on.team_in_possession_id == scene.match.team_ids["home"]
    assert scene.frames.loc[28183, "ball_poss_team_id"] == scene.match.team_ids["away"]
    assert {m.team for m in _block(scene.at(28183)).marks} == {"away"}


@requires_data
def test_the_provider_s_lines_join_each_row_in_order_and_only_under_an_organised_defence(scene):
    """Possession 8_508 (frames 25232 to 25251) is read as an organised 5-1-3-1: two lines, of
    five and of three, each joining its players in `recompute.defensive_lines`'s order; Hollman's
    possession at 28160 is read as no organised defence, and nothing is drawn there."""
    ctx = scene.at(25240)
    (out,) = layers.run(layers.get("defensive_lines"), ctx)
    pp = scene.events[scene.events.event_id == "8_508"].iloc[0]
    keepers = set(scene.match.roster.player_id[scene.match.roster.position == "GK"])
    attacking = "home" if pp.team_id == scene.match.team_ids["home"] else "away"
    lines = recompute.defensive_lines(
        recompute.Scene.of(ctx.players, attacking, pp.attacking_side, keepers), 5131)
    at = ctx.players.set_index("player_id")[["x", "y"]]
    assert [len(m.xy) for m in out.marks] == [5, 3]
    for mark, ids in zip(out.marks, lines.values()):
        assert np.array_equal(mark.xy, at.loc[ids].to_numpy(float))
        assert mark.team == ("away" if attacking == "home" else "home")
    assert layers.get("defensive_lines").title(ctx) == "Defensive lines"
    (none,) = layers.run(layers.get("defensive_lines"), scene.at(28160))
    assert none.marks == ()
    assert layers.get("defensive_lines").title(scene.at(28160)) == (
        "No defensive lines: the provider reads no organised defence")
    (last,) = layers.run(layers.get("defensive_lines", lines=("last",)), ctx)
    assert [len(m.xy) for m in last.marks] == [5]
    first = layers.get("defensive_lines", lines=("first",))
    assert layers.run(first, ctx)[0].marks == ()
    assert first.title(ctx) == "No defensive lines: the structure has none of the lines asked for"


def test_the_last_line_is_the_deepest_outfield_defender_and_its_height_to_his_own_goal():
    """Away defend the goal at +52.5 m: their keeper at 48 m is left out, so the line is the
    defender at 30 m, 22.5 m from his goal, drawn across the pitch in their shirt."""
    ctx = _ctx()
    (out,) = layers.run(layers.get("last_line"), ctx)
    line, label = out.marks
    np.testing.assert_allclose(line.xy, [(30.0, -34.0), (30.0, 34.0)])
    assert line.team == label.team == "away" and label.text == f"{22.5:.0f} m from goal"
    assert out.provenance == "derived"
    (bare,) = layers.run(layers.get("last_line", height=False), ctx)
    assert [m.kind for m in bare.marks] == ["line"]
    assert layers.run(layers.get("last_line"), _ctx(phase_team=None))[0].marks == ()
    with pytest.raises(ValueError, match="source"):
        layers.get("last_line", source="events")


@requires_data
def test_the_last_line_from_the_tracking_meets_the_provider_s_and_each_says_which_it_reads(scene):
    """On the first frame of every possession of 1996435 that carries the provider's line, a
    turnover's first touch included, where the phase can still be the other team's: the two
    sources agree to a median under 0.2 m and within 0.5 m on more than nine in ten (measured at
    0.11 m and 96%); the provider's is its own value, which a moved frame does not offer and the
    layer says it leaves out, in its title too, while the tracking's moves with the players."""
    ev = scene.events
    pp = ev[(ev["event_type"] == "player_possession") & ev["last_defensive_line_x_start"].notna()
            & ev["frame_start"].isin(scene.frames.index)]
    tracked, stamped = layers.get("last_line"), layers.get("last_line", source="provider")
    gaps = []
    for row in pp.itertuples():
        ctx = scene.at(int(row.frame_start))
        a, b = layers.run(tracked, ctx)[0].marks, layers.run(stamped, ctx)[0].marks
        if a and b:
            gaps.append(abs(a[0].xy[0, 0] - b[0].xy[0, 0]))
            assert b[0].xy[0, 0] == row.last_defensive_line_x_start
    gaps = np.array(gaps)
    assert len(gaps) > 500 and np.median(gaps) < 0.2 and (gaps < 0.5).mean() > 0.9
    assert "tracking" in tracked.credit() and "tracking" not in stamped.credit()
    ctx = scene.at(int(pp["frame_start"].iloc[0]))
    moved = layers.Context(ctx.match, ctx.frame, ctx.players, ctx.events, frozenset({1}), scene)
    assert layers.run(stamped, moved)[0].marks == ()
    assert stamped.absent(moved) == ("SkillCorner's last line",)
    assert stamped.title(moved) == (
        "No defensive line: the provider's is not offered on a moved frame")
    assert stamped.absent(ctx) == () == tracked.absent(moved)
    assert stamped.title(ctx) == tracked.title(moved) == "Height of the defensive line"
    (out,) = layers.run(tracked, moved)
    assert out.marks and out.provenance == "moved"


def test_a_line_the_provider_does_not_name_is_refused():
    with pytest.raises(ValueError, match="last, second_last, first"):
        layers.get("defensive_lines", lines=("middle",))
    with pytest.raises(ValueError, match="last, second_last, first"):
        layers.get("pass_lines", lines=("middle",))


def test_a_path_crosses_a_line_between_its_players_or_past_its_end_held_flat():
    """A line of two players at x = 0, 5 m either side of the middle: a path along y = 0 crosses
    between them, one along y = 20 crosses the line held flat at x = 0 past the top player, and
    one that stops short of x = 0 crosses nothing."""
    from trackviz import block
    line = np.array([(0.0, 5.0), (0.0, -5.0)])
    np.testing.assert_allclose(block.crossing(line, np.array([-10.0, 0.0]),
                                              np.array([10.0, 0.0]), 68.0), [0.0, 0.0])
    hit = block.crossing(line, np.array([-10.0, 20.0]), np.array([10.0, 20.0]), 68.0)
    np.testing.assert_allclose(hit, [0.0, 20.0])
    np.testing.assert_allclose(block._end_passed(line, hit), [0.0, 5.0])
    assert block._end_passed(line, np.array([0.0, 1.0])) is None
    assert block.crossing(line, np.array([-10.0, 0.0]), np.array([-5.0, 0.0]), 68.0) is None


def _flagged(ctx) -> dict[int, list[tuple[str, str]]]:
    """Each live option's player and the lines the provider flags it as breaking, with how,
    read off the events themselves."""
    from trackviz.passing_options import live
    out = {}
    for o in live(ctx).to_dict("records"):
        out[int(o["player_id"])] = [(n, o[f"{n}_line_break_type"]) for n in recompute.LINES
                                    if o.get(f"{n}_line_break") is True]
    return out


def _off(point: np.ndarray, polyline: np.ndarray) -> float:
    """How far `point` lies from the nearest segment of `polyline`, in metres."""
    a, b = polyline[:-1], polyline[1:]
    t = np.clip(((point - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
    return float(np.min(np.hypot(*(a + t[:, None] * (b - a) - point).T)))


@requires_data
def test_the_breaks_are_the_provider_s_flags_drawn_where_each_option_crosses(scene):
    """At 790 four options are live and the provider flags three as breaking lines: each of the
    three carries a word by its player naming the furthest flagged line and how the provider says
    it breaks it, and every point lies on a drawn line, the line held flat past its end
    included."""
    from trackviz import block
    ctx = scene.at(790)
    lines, breaks, words = layers.run(layers.get("pass_lines"), ctx)
    flagged = _flagged(ctx)
    assert len(flagged) == 4 and sum(bool(f) for f in flagged.values()) == 3
    assert set(words.values.index) == {p for p, f in flagged.items() if f}
    for pid, word in words.values.items():
        name, kind = flagged[pid][0]
        assert word == f"{kind.capitalize()} the {block.LINE_WORDS[name]}"
    points = [m.xy[0] for m in breaks.marks if m.kind == "point"]
    assert len(points) == sum(len(f) for f in flagged.values())
    for point in points:
        assert min(_off(point, m.xy) for m in lines.marks) < 1e-6
    assert breaks.style == "line_breaks" and lines.style == "kit"
    assert layers.get("pass_lines").title(ctx) == "Options that break the lines"


@requires_data
def test_on_a_moved_frame_the_crossing_is_recomputed(scene):
    """On a moved frame the provider's flags are not offered: every word drawn is
    `recompute.line_break`'s reading from the ball to the option's player on that frame, and at
    790 it reads at least one."""
    from trackviz import block
    from trackviz.passing_options import live
    ctx = scene.at(790)
    moved = layers.Context(ctx.match, ctx.frame, ctx.players, ctx.events, frozenset({1}), scene)
    out = layers.run(layers.get("pass_lines"), moved)
    side, rows, seen = block.structure(moved)
    want = {}
    for o in live(moved).to_dict("records"):
        a, b = (seen.at(int(o[k])) for k in ("player_in_possession_id", "player_id"))
        kinds = [(n, recompute.line_break(ids, seen, seen, a, b)) for n, ids in rows.items()]
        kinds = [(n, k) for n, k in kinds if k]
        if kinds:
            name, kind = kinds[0]
            want[int(o["player_id"])] = f"{kind.capitalize()} the {block.LINE_WORDS[name]}"
    got = out[2].values.to_dict() if len(out) == 3 else {}
    assert got and got.items() <= want.items() and all(o.provenance == "moved" for o in out)
