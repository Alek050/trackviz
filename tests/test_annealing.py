"""annealing.py: databallpy's annealing through its own classes. A frame goes to databallpy and
back; the limits bound each player from where he started; each thing `Annealing` changes is run
against the stock class on a toy objective whose answer is known, one defender 5 m from a spot;
the threat of the pitch-control objective lies the way the team on the ball attacks; on a real
frame a suggestion lowers the danger inside its limits and draws as a moved frame; and the
measure in docs/research/checks/annealing.py reads each pass's winner from an empty folder."""
import math

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

pytest.importorskip("databallpy")

from conftest import requires_data  # noqa: E402
from databallpy.optimization.constraints import TTIConstraint  # noqa: E402
from databallpy.optimization.objectives import WeightedPitchControlObjective  # noqa: E402
from databallpy.optimization.optimization import (  # noqa: E402
    ObjectiveTerm,
    ObjectiveType,
    optimize_tracking_frame,
)
from databallpy.optimization.simulated_annealing import SimulatedAnnealing  # noqa: E402

from trackviz import annealing, layers, whatif  # noqa: E402
from trackviz.io import Match  # noqa: E402

ROSTER = pd.DataFrame({"player_id": [1, 2, 3, 4], "team": ["home", "home", "away", "away"],
                       "position": ["GK", "CF", "CB", "GK"]})
FRAME = 28163


def _ctx(period: int = 1, away_vx: float = 0.0) -> layers.Context:
    """Home attack +x in the first half: their striker on the ball at the centre spot, the away
    defender 3 m to his right at (5, 0), and a keeper each."""
    match = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
                  ROSTER, {})
    frame = pd.Series({"frame_id": 5, "period": period, "ball_x": 0.0, "ball_y": 0.0,
                       "ball_z": 0.0})
    p = pd.DataFrame({"frame_id": 5, "player_id": [1, 2, 3, 4], "team": ROSTER["team"],
                      "x": [-48.0, 0.0, 5.0, 48.0], "y": [0.0, 0.0, 0.0, 0.0],
                      "vx": [0.0, 0.0, away_vx, 0.0], "vy": 0.0})
    return layers.Context(match, frame, p.astype({c: "float32" for c in ("x", "y", "vx", "vy")}))


class Near(ObjectiveTerm):
    """`offset` minus the metres from the away defender to the centre spot, and how often it was
    asked."""

    def __init__(self, offset: float = 0.0) -> None:
        super().__init__(computation_type=ObjectiveType.PLAYER)
        self.offset, self.calls = offset, 0

    def compute(self, f: pd.Series) -> float:
        self.calls += 1
        return self.offset - float(np.hypot(f["away_3_x"], f["away_3_y"]))


def _search(algorithm, objective, seed, constraints=(), movers=("away_3",), **kw):
    """A search of the toy frame with either class, at databallpy's own step of 0.2 m."""
    game = annealing.Game(annealing.Bridge(_ctx()), "home")
    if algorithm is SimulatedAnnealing:
        kw["verbose"] = False
    kw.setdefault("distance_perturbation", 0.2)
    return optimize_tracking_frame(game, 5, [objective], [1.0], list(constraints), algorithm,
                                   defending_players_to_optimize=list(movers),
                                   random_state=seed, **kw)


def _start() -> pd.Series:
    return annealing.Game(annealing.Bridge(_ctx()), "home").tracking_data.iloc[0]


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


def test_a_frame_goes_to_databallpy_and_back_with_only_what_changed_flagged():
    """The frame as databallpy reads it, put back, is the frame itself; a row that moves the
    away defender flags him alone and keeps his velocity, one that changes his velocity carries
    it, and a missing velocity is no change. The game holds that row, the team on the ball, the
    pitch and each team's columns."""
    ctx = _ctx()
    bridge = annealing.Bridge(ctx)
    assert bridge.keys == ["home_1", "home_2", "away_3", "away_4"]
    assert bridge.context(bridge.row) is ctx
    row = bridge.row.copy()
    row["away_3_x"] += 1.5
    moved = bridge.context(row)
    assert moved.moved == frozenset({3}) and bridge.moves(bridge.values(row)) == {3: (6.5, 0.0)}
    assert tuple(moved.players.set_index("player_id").loc[3, ["x", "y", "vx"]]) == (6.5, 0.0, 0.0)
    row["away_3_vy"] = -2.0
    assert bridge.moves(bridge.values(row)) == {3: (6.5, 0.0, 0.0, -2.0)}
    blank = bridge.was.copy()
    blank[0, 2:] = np.nan
    bridge.was[0, 2:] = np.nan
    assert bridge.moves(blank) == {}
    game = annealing.Game(annealing.Bridge(ctx), "home")
    held = game.tracking_data.loc[[5]].iloc[0]
    assert held["team_possession"] == "home" and held["away_3_x"] == 5.0
    assert game.pitch_dimensions == [105.0, 68.0]
    assert game.get_column_ids("away") == ["away_3", "away_4"] and len(game.get_column_ids()) == 4


def test_the_limits_bound_a_player_along_each_axis_from_where_he_started():
    """Groom et al.'s bounds as constraints: 2 m along each axis from the starting frame, so a
    diagonal of 2 and 2 is inside and 2.01 along one is out, however many steps got him there;
    2 m/s on each component of his velocity; and his speed under his cap, or under the speed he
    already had where that was over it, with no bound for a player given no cap."""
    start = _start()

    def at(**changes):
        row = start.copy()
        for k, v in changes.items():
            row[f"away_3_{k}"] = v
        return row

    place = annealing.Displacement(start)
    assert place.check(at(x=7.0, y=-2.0), "away_3") and place.check(start, "away_3")
    assert not place.check(at(x=7.01), "away_3") and not place.check(at(y=2.01), "away_3")
    assert annealing.Displacement(start, 0.5).check(at(x=5.5), "away_3")
    assert not annealing.Displacement(start, 0.5).check(at(x=5.6), "away_3")
    turn = annealing.VelocityChange(start)
    assert turn.check(at(vx=2.0, vy=-2.0), "away_3") and not turn.check(at(vx=-2.01), "away_3")
    cap = annealing.SpeedCap(start, {"away_3": 6.0, "nobody_9": 6.0})
    assert cap.check(at(vx=3.6, vy=4.8), "away_3") and not cap.check(at(vx=3.7, vy=4.8), "away_3")
    assert cap.check(at(vx=30.0), "away_4")
    fast = annealing.Game(annealing.Bridge(_ctx(away_vx=7.0)), "home").tracking_data.iloc[0]
    own = annealing.SpeedCap(fast, {"away_3": 6.0})
    assert own.check(fast, "away_3") and not own.check(at(vx=7.1), "away_3")


def test_an_objective_below_zero_is_searched_where_the_stock_class_returns_the_start():
    """Minus the metres to the spot is -5 on the starting frame and under 0 everywhere. The stock
    class starts its best at 0, which no frame scores, so on every seed it returns the frame
    unmoved with a result of 0. `Annealing` scores the start, -5, and returns a frame whose own
    score, worked out here, is its result, within 0.1 m of the spot."""
    start = _start()
    assert Near().compute(start) == -5.0
    for seed in range(5):
        stock = _search(SimulatedAnnealing, Near(), seed, num_iterations=300)
        assert stock.best_result == 0
        pd.testing.assert_series_equal(stock.best_frame, start)
        ours = _search(annealing.Annealing, Near(), seed, num_iterations=300)
        left = float(np.hypot(ours.best_frame["away_3_x"], ours.best_frame["away_3_y"]))
        assert ours.start == -5.0 and ours.best_result == pytest.approx(-left) and left < 0.1


def test_a_move_is_judged_against_where_the_search_stands_where_the_stock_stalls():
    """100 minus the metres to the spot is above 0 everywhere, so the stock's best of 0 is beaten
    at once. It still stalls: hot at 144 against steps worth a tenth, it takes nearly every
    proposal for some seventy, until 144 x 0.9^k falls under a step's worth, then only one that
    beats its best from wherever it wandered to. Over ten seeds it ends under 1 m nearer the
    spot on most (measured on 8), and `Annealing`, which judges a move against the frame it
    stands on and starts on the scale of its steps, ends within 0.1 m of it on all ten. The
    stall needs both of the stock's choices: with either one alone a search still arrives, so
    this case pins the two changes together and neither by itself."""
    gained = {}
    for name, algorithm in (("stock", SimulatedAnnealing), ("ours", annealing.Annealing)):
        found = [_search(algorithm, Near(100.0), seed, num_iterations=300) for seed in range(10)]
        gained[name] = np.array([5 - np.hypot(r.best_frame["away_3_x"], r.best_frame["away_3_y"])
                                 for r in found])
    assert (gained["stock"] < 1.0).sum() >= 5
    assert (gained["ours"] > 4.9).all()


def test_the_temperature_starts_on_the_scale_of_the_objective_s_own_losses():
    """The stock temperature starts at 100 / ln 2, 144, whatever the objective. `Annealing`
    takes its first 30 proposals only when they improve, and starts from the mean loss of those
    that worsen over ln 2, read back here off the recorded steps: under 1 on this objective. It
    cools by databallpy's own 0.9 a proposal, or by the rate given."""
    game = annealing.Game(annealing.Bridge(_ctx()), "home")
    stock = SimulatedAnnealing(game, 5, [Near()], [1.0], verbose=False)
    assert stock.T_0 == pytest.approx(100 / math.log(2)) and stock.cooling_rate == 0.9
    found = _search(annealing.Annealing, Near(), 0, num_iterations=100)
    steps = found.steps
    assert len(steps) == 100 and (steps["temperature"][:30] == 0).all()
    standing, losses = found.start, []
    for score in steps["score"][:30]:
        if score > standing:
            standing = score
        elif score < standing:
            losses.append(standing - score)
    first = float(np.mean(losses)) / math.log(2)
    assert 0 < first < 1 and len(losses) >= 5
    assert steps["temperature"].iloc[30] == pytest.approx(first * 0.9)
    assert steps["temperature"].iloc[-1] == pytest.approx(first * 0.9 ** 70)
    halved = _search(annealing.Annealing, Near(), 0, num_iterations=100, cooling_rate=0.5).steps
    assert halved["temperature"].iloc[31] == pytest.approx(0.5 * halved["temperature"].iloc[30])


class Together(ObjectiveTerm):
    """10 with the away defender and his keeper both a metre or more up the pitch, and under 0,
    the worse the further either stands from his start, with only one of them there or none."""

    def __init__(self) -> None:
        super().__init__(computation_type=ObjectiveType.PLAYER)

    def compute(self, f: pd.Series) -> float:
        a, b = f["away_3_x"] - 5.0, f["away_4_x"] - 48.0
        return 10.0 if a >= 1.0 and b >= 1.0 else -(a * a + b * b)


def test_scattered_proposals_find_a_move_that_pays_only_when_two_players_make_it():
    """An objective of 0 on the starting frame, lower for any move of one player alone and 10
    with both a metre up the pitch. Stepping one player at a time, the search ends where it
    started on every one of ten seeds; with its first 100 proposals scattered, every player to
    move at random inside 2 m of his start, it ends on the 10 on all ten. A scattered proposal
    has a row for each player it moved, inside the limit, and the steps after it one."""
    start = _start()
    limit = [annealing.Displacement(start)]
    for seed in range(10):
        kw = {"constraints": limit, "movers": ("away_3", "away_4"), "num_iterations": 300}
        assert _search(annealing.Annealing, Together(), seed, **kw).best_result == 0.0
        found = _search(annealing.Annealing, Together(), seed, scatter=100, **kw)
        assert found.best_result == 10.0
    steps = found.steps
    rows = steps.groupby("iteration").size()
    assert (rows[:100] == 2).all() and (rows[100:] == 1).all() and len(rows) == 300
    first = steps[steps["iteration"] <= 100]
    assert set(first["player"]) == {"away_3", "away_4"}
    moved = first["x"].to_numpy() - np.where(first["player"] == "away_3", 5.0, 48.0)
    assert 1.5 < np.abs(moved).max() <= 2.0 and (first["y"].abs() <= 2.0).all()
    assert (first.groupby("iteration")["score"].nunique() == 1).all()


def test_every_step_is_recorded_and_a_refused_one_is_not_scored():
    """With the defender held within 0.3 m of his start, many proposals are refused: each of the
    60 has its row, a refused one with no place and no score, never accepted, and the objective
    is asked once for the start and once per proposal that was not refused. Every place scored
    is inside the limit, and the accepted steps up to the last best one, replayed, give the
    frame returned."""
    start, objective = _start(), Near()
    found = _search(annealing.Annealing, objective, 0, num_iterations=60,
                    constraints=[annealing.Displacement(start, 0.3)])
    steps = found.steps
    refused = steps["score"].isna()
    assert list(steps["iteration"]) == list(range(1, 61)) and 5 < refused.sum() < 55
    assert steps.loc[refused, ["x", "y"]].isna().all(axis=None)
    assert not steps.loc[refused, ["accepted", "best"]].any(axis=None)
    assert objective.calls == 1 + int((~refused).sum())
    scored = steps[~refused]
    assert (np.abs(scored[["x", "y"]].to_numpy() - (5.0, 0.0)) <= 0.3).all()
    assert (steps["player"] == "away_3").all()
    last = steps[steps["accepted"] & (steps["iteration"] <= steps.loc[steps["best"],
                                                                  "iteration"].max())].iloc[-1]
    assert (found.best_frame["away_3_x"], found.best_frame["away_3_y"]) == (last["x"], last["y"])
    assert found.best_result == last["score"] == steps["score"].max()


def test_a_velocity_is_searched_only_when_asked_inside_its_change_and_its_cap():
    start = _start()
    still = _search(annealing.Annealing, Near(), 0, num_iterations=60).steps
    assert (still[["vx", "vy"]] == 0).all(axis=None)
    limits = [annealing.VelocityChange(start, 1.0), annealing.SpeedCap(start, {"away_3": 1.2})]
    turned = _search(annealing.Annealing, Near(), 0, num_iterations=200, constraints=limits,
                     velocity_perturbation=0.5).steps.dropna(subset=["score"])
    v = turned[["vx", "vy"]].to_numpy(float)
    assert len(turned) > 50 and (np.abs(v) <= 1.0).all() and (np.hypot(*v.T) <= 1.2).all()
    assert np.abs(v).max() > 0.5


def test_the_threat_lies_the_way_the_team_on_the_ball_attacks_for_either_team():
    """With an xG that peaks on the goal attacked: for the home team, attacking +x in the first
    half, the grid databallpy weighs peaks on the right goal line; for the away team, on the left
    one; and in the second half each on the other. That grid is the one handed over, cell for
    cell, where the stock objective, handed it as it lies, holds its mirror for an away team.
    The value is the objective's own on the frame, and rises with the defender nearer the goal
    his team defends."""
    def peak(x, y, goal):
        return np.exp(-np.hypot(x - goal, y) / 10.0)

    for period, team, column in ((1, "home", 105), (1, "away", 0), (2, "home", 0),
                                 (2, "away", 105)):
        ctx = _ctx(period)
        o = annealing.WeightedControl(ctx, team, xg=peak)
        assert o.threat.shape == (68, 106) and np.array_equal(o.term.xt_array, o.threat)
        assert np.unravel_index(o.threat.argmax(), o.threat.shape)[1] == column, (period, team)
    home = annealing.WeightedControl(_ctx(), "home", xg=peak)
    away = annealing.WeightedControl(_ctx(), "away", xg=peak)
    game = annealing.Game(away.bridge, "away")
    stock = WeightedPitchControlObjective(game, game.tracking_data.iloc[0], xt_array=away.threat)
    assert np.array_equal(stock.xt_array, np.fliplr(away.threat))
    assert not np.array_equal(stock.xt_array, away.threat)
    ctx = _ctx()
    assert home.value(ctx) == home.compute(home.bridge.row) > 0
    deeper = whatif.move(ctx, {3: (40.0, 0.0)})
    assert home.value(deeper) > home.value(ctx)
    assert (home.sign, home.defenders_only, away.sign) == (1.0, True, 1.0)


def test_the_measure_reads_each_pass_s_winner_when_it_tunes_from_an_empty_folder():
    """docs/research/checks/annealing.py tunes every variant at once on an empty folder and reads
    the variant each pass chose among its own, in the order of the passes: where a variant of
    the second pass beats the first pass's best, both are read, the first pass's first, as its
    saved output gives them; where one variant wins both passes, it is read once."""
    import runpy
    from pathlib import Path
    check = runpy.run_path(str(Path(__file__).parents[1] / "docs" / "research" / "checks"
                               / "annealing.py"), run_name="annealing_check")
    first, later = check["PASSES"][0][0], check["PASSES"][1][-1]
    assert later not in check["PASSES"][0]

    def tuned(gains: dict) -> pd.DataFrame:
        return pd.DataFrame([{"frame_id": f, "seed": s, "variant": v, "start": 4.0,
                              f"at_{check['BUDGET']}": 4.0 - gains.get(v, 0.5)}
                             for f in (1, 2) for s in check["SEEDS"] for v in check["TUNED"]])

    assert check["winners"](tuned({first: 1.0, later: 2.0})) == [first, later]
    assert check["winners"](tuned({first: 3.0, later: 2.0})) == [first]


@requires_data
def test_the_pitch_control_objective_weighs_by_the_package_s_xg_unless_given_one(scene):
    """With no xG given, the threat is `trackviz.xg` of each of databallpy's cells as the team on
    the ball sees it, its goal at the end it attacks, worked out here cell by cell: at 28163
    Sydney attack -x, so the threat peaks on the left goal line."""
    from trackviz import accessible_space
    from trackviz import xg as location_xg
    ctx = scene.at(FRAME)
    o = annealing.WeightedControl(ctx)
    length, width = scene.match.pitch_length, scene.match.pitch_width
    gx, gy = np.meshgrid(np.linspace(-length / 2, length / 2, 106),
                         np.linspace(-width / 2, width / 2, 68))
    d = accessible_space.direction(ctx, o.team)
    want = location_xg.value(gx * d, gy * d, length / 2, location_xg.fit())
    assert (o.team, d) == ("home", -1) and np.allclose(o.threat, want)
    assert 0 < o.threat.max() <= 1
    assert np.unravel_index(o.threat.argmax(), o.threat.shape)[1] == 0


@requires_data
def test_a_suggestion_lowers_the_danger_inside_its_limits_and_says_how_it_got_there(scene):
    """At 28163 of 1996435, 150 proposals on the dangerous space Sydney reach. The value on the
    frame and on the suggestion are `accessible_space.space`'s own, and the second is lower;
    only Adelaide's players moved, none past 2 m along an axis, each at the velocity he had;
    the same seed gives the same frame and another seed another; and the steps, the first fifth
    of the proposals scattered over all eleven and the rest one player each, replay to the
    suggestion at the last best one and to the frame given at none."""
    pytest.importorskip("accessible_space")
    from trackviz import accessible_space
    ctx = scene.at(FRAME)
    s = annealing.suggest(ctx, iterations=150)
    row = s.values.loc["Dangerous space conceded"]
    assert row["start"] == pytest.approx(accessible_space.space(ctx, n_angles=30).dangerous)
    assert row["suggestion"] == pytest.approx(
        accessible_space.space(s.frame, n_angles=30).dangerous)
    assert row["suggestion"] < row["start"] and s.weights == (1.0,)
    d = whatif.displacement(s.frame)
    away = set(ctx.players.loc[ctx.players["team"] == "away", "player_id"])
    assert set(d.index) == set(s.frame.moved) <= away and len(d) >= 5
    assert (d["metres"] > 0).all() and not d["moved_velocity"].any()
    assert np.abs(d[["x", "y"]].to_numpy() - d[["x0", "y0"]].to_numpy()).max() <= (
        annealing.LIMIT_M + 1e-5)
    again = annealing.suggest(ctx, iterations=150)
    pd.testing.assert_frame_equal(again.frame.players, s.frame.players)
    other = annealing.suggest(ctx, iterations=150, seed=1)
    assert not other.frame.players[["x", "y"]].equals(s.frame.players[["x", "y"]])
    rows = s.steps.groupby("iteration").size()
    assert list(s.steps.columns) == annealing.STEPS and list(rows.index) == list(range(1, 151))
    assert (rows[:30] == 11).all() and (rows[30:] == 1).all()
    assert set(s.steps["player_id"]) <= away and (s.steps["team"] == "away").all()
    last = int(s.steps.loc[s.steps["best"], "iteration"].max())
    pd.testing.assert_frame_equal(s.at(last).players, s.frame.players)
    assert s.at(0) is ctx and s.at(last).moved == s.frame.moved


@requires_data
def test_asked_a_suggestion_searches_velocities_too_inside_two_m_s_and_each_cap(scene):
    """With `velocity`, a moved player's velocity moves too. The bounds are on the velocity a
    model reads, the causal one, which the search starts from: each component within 2 m/s of
    it, and the speed under his cap, his `psv99`, or under the speed he had where that was over
    it. The velocity found is the one drawn too, so both of the frame's read the same."""
    pytest.importorskip("accessible_space")
    from trackviz.pitch_control import velocities
    ctx = scene.at(FRAME)
    s = annealing.suggest(ctx, velocity=True, iterations=150)
    d = whatif.displacement(s.frame)
    assert d["moved_velocity"].sum() >= 5
    turned = list(d.index[d["moved_velocity"]])
    was, now = (np.column_stack(velocities(c.players.set_index("player_id").loc[turned]))
                for c in (ctx, s.frame))
    assert 0.5 < np.abs(now - was).max() <= annealing.LIMIT_MS + 1e-5
    caps = annealing.speed_caps(scene.match).reindex(turned).to_numpy()
    assert (np.hypot(*now.T) <= np.maximum(caps, np.hypot(*was.T)) + 1e-5).all()
    assert np.allclose(now, d.loc[turned, ["vx", "vy"]].to_numpy(), atol=1e-5)
    assert np.abs(d[["x", "y"]].to_numpy() - d[["x0", "y0"]].to_numpy()).max() <= (
        annealing.LIMIT_M + 1e-5)
    # the cap binds: free, some end faster than they ran; capped at his own speed, nobody does
    assert (np.hypot(*now.T) > np.hypot(*was.T) + 0.1).any()
    away = ctx.players[ctx.players["team"] == "away"].set_index("player_id")
    own = {int(p): float(v) for p, v in zip(away.index, np.hypot(*velocities(away)))}
    held = annealing.suggest(ctx, velocity=True, iterations=150, caps=own).frame
    slowed = list(whatif.displacement(held).query("moved_velocity").index)
    ends = np.hypot(*velocities(held.players.set_index("player_id").loc[slowed]))
    assert len(slowed) >= 3 and (ends <= np.array([own[p] for p in slowed]) + 1e-5).all()


@requires_data
def test_each_objective_searches_and_what_cannot_be_searched_is_refused(scene):
    """Each of the four objectives, 40 proposals from 28163: the suggestion is no worse than the
    frame by its own sign, and its notes write both values under its words. An unknown objective
    or player, a frame with the ball out of play, the pressure with nobody on the ball, and the
    pitch-control objective asked to move the team on the ball are each refused; and a search
    over one player moves him alone."""
    pytest.importorskip("accessible_space")
    ctx = scene.at(FRAME)
    for name, kind in annealing.OBJECTIVES.items():
        s = annealing.suggest(ctx, name, iterations=40)
        (o,) = s.objectives
        row = s.values.loc[o.words]
        assert isinstance(o, kind) and o.sign * (row["suggestion"] - row["start"]) >= 0, name
        assert s.notes() == {o.words: [("Frame as it was", o.written(row["start"])),
                                       ("With the suggestion", o.written(row["suggestion"]))]}
    with pytest.raises(KeyError, match="no objective"):
        annealing.suggest(ctx, "xthreat")
    with pytest.raises(KeyError, match=r"\[99\] are not on frame"):
        annealing.suggest(ctx, players=[99])
    out = next(int(f) for f in scene.frames.index if scene.in_possession(int(f)) is None
               and len(scene.at(int(f)).players))
    with pytest.raises(ValueError, match="no team is on the ball"):
        annealing.suggest(scene.at(out))
    with pytest.raises(ValueError, match="nobody is on the ball"):
        annealing.suggest(scene.at(28183), "pressure")
    with pytest.raises(ValueError, match="only the moves of the team without the ball"):
        annealing.suggest(ctx, "control", players=[133852])
    one = annealing.suggest(ctx, players=[51005], iterations=40)
    assert one.frame.moved == frozenset({51005}) and set(one.steps["player_id"]) == {51005}


@requires_data
def test_databallpy_s_reach_constraint_refuses_a_running_player_the_spot_he_stands_on(scene):
    """Why `TTIConstraint` is not among the limits: it measures the time from where a player
    will be after 0.7 s at his velocity, so on 28163 it refuses every defender running at 2.5
    m/s or more the spot he stands on, and keeps every one under 2 m/s; `Displacement` keeps
    them all."""
    game = annealing.Game(annealing.Bridge(scene.at(FRAME)), "home")
    start = game.tracking_data.iloc[0]
    reach, place = TTIConstraint(game, start), annealing.Displacement(start)
    speed = {k: float(np.hypot(start[f"{k}_vx"], start[f"{k}_vy"]))
             for k in game.get_column_ids("away")}
    fast, slow = [k for k, v in speed.items() if v >= 2.5], [k for k, v in speed.items() if v < 2]
    assert len(fast) >= 5 and len(slow) >= 2
    assert not any(reach.check(start, k) for k in fast) and all(reach.check(start, k)
                                                               for k in slow)
    assert all(place.check(start, k) for k in speed)


@requires_data
def test_the_speed_caps_are_each_player_s_highest_psv99_and_the_median_for_one_without(scene):
    """Against the file read here: a player's cap is the highest `psv99` of his rows, km/h over
    3.6, and one with no row takes the median of the players who have one. 1996435 has both."""
    from trackviz.io import skillcorner as sc
    rows = sc.read_aggregates("physical")
    caps = annealing.speed_caps(scene.match)
    assert list(caps.index) == list(scene.match.roster["player_id"]) and caps.notna().all()
    best = rows.sort_values("psv99").drop_duplicates("player_id", keep="last").set_index(
        "player_id")["psv99"] / 3.6
    have = caps.index.isin(best.index)
    assert have.any() and (~have).any()
    assert np.allclose(caps[have], best.reindex(caps.index[have]))
    assert np.allclose(caps[~have], float(best.median()))
    assert 6.5 < caps.min() <= caps.max() < 9.5


@requires_data
def test_a_suggestion_draws_as_a_moved_frame_with_its_objective_before_and_after(scene):
    """The suggestion's figure is the moved frame's (`canvas.figure`), under the objective's own
    layer in the objective's words for it, with the objective on the frame as it was and with
    the suggestion in the legend, over the moved players' group; a step draws the search as it
    stood then, with its value there, and says which. Each of the four objectives draws."""
    pytest.importorskip("accessible_space")
    import matplotlib.pyplot as plt

    from trackviz.viz import canvas
    ctx = scene.at(FRAME)
    s = annealing.suggest(ctx, iterations=40)
    (o,) = s.objectives
    start = o.written(s.values.loc[o.words, "start"])
    for step, words in ((None, "With the suggestion"), (10, "At step 10")):
        c = s.figure(step=step)
        texts = [x.get_text() for x in c.legend.ax.texts]
        plt.close(c.fig)
        at = texts.index(o.words)
        now = s.values.loc[o.words, "suggestion"] if step is None else o.value(s.at(step))
        assert texts[at + 1:at + 5] == ["Frame as it was", start, words, o.written(now)]
        assert at < texts.index(canvas.MOVED)
        assert "Dangerous space" in texts and "Accessible space" not in texts
    for name, key in (("control", "Pitch control"), ("pressure", "Pressure on the ball"),
                      ("obso", "OBSO")):
        other = annealing.suggest(ctx, name, iterations=20)
        c = other.figure()
        texts = [x.get_text() for x in c.legend.ax.texts]
        plt.close(c.fig)
        (o,) = other.objectives
        assert {key, o.words, canvas.MOVED} <= set(texts), name


@requires_data
def test_a_set_of_players_moved_alone_never_does_worse_than_the_sets_inside_it(monkeypatch):
    """Every one, two and three of the eleven without the ball on 28163, each search's score
    written by hand: a pair whose own search ends below one of its players alone keeps that
    player's move and leaves the other where he was, a trio passes on what its best pair has, and
    the sets come best first."""
    def scripted(match_id, frame, objective, root, search, players):
        score = {1: 1.0 + players[0] % 7, 2: 0.5, 3: 0.2}[len(players)]
        return annealing.Apart(players, {players[0]: (1.0, 2.0)}, {}, score)
    monkeypatch.setattr(annealing, "_apart", scripted)
    sets = annealing.apart(1996435, FRAME, jobs=1)
    by = {a.players: a for a in sets}
    assert [sum(len(p) == k for p in by) for k in (1, 2, 3)] == [11, 55, 165]
    for p, a in by.items():
        alone = max((by[(i,)] for i in p), key=lambda b: b.score)
        assert a.score == alone.score and a.to == alone.to
    assert [a.score for a in sets] == sorted((a.score for a in sets), reverse=True)


@requires_data
def test_the_players_moved_alone_come_out_the_same_in_two_processes_as_in_one():
    """One search of 20 proposals for each of the eleven without the ball on 28163: who, where to,
    the lines and the score, the same in two processes; each moves its own player alone, and its
    lines are the frame as it was and now."""
    pytest.importorskip("accessible_space")
    one, two = (annealing.apart(1996435, FRAME, upto=1, jobs=j, iterations=20) for j in (1, 2))
    assert one == two and len(one) == 11
    for a in one:
        assert set(a.to) <= set(a.players) and (a.score == -math.inf) == (not a.to)
        ((_, lines),) = a.notes.items()
        assert [w for w, _ in lines] == ["Frame as it was", "Now"]
