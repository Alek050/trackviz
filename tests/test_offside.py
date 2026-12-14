"""offside.py against Law 11 of the IFAB's Laws of the Game 2024/25 and the logic scenarios of
FIFA's Quality Programme for Offside Technology test manual (Table 4): the line that decides, in
both directions of play, off a point or a body; the moments a position is judged at; and a
frame-by-frame reading of the rule on a real match."""
import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from trackviz import offside
from trackviz.io import Match
from trackviz.io import skillcorner as sc

MATCH = Match(match_id=1, pitch_length=105.0, pitch_width=68.0,
              play_direction=("left_to_right", "right_to_left"), team_ids={"home": 10, "away": 20},
              roster=pd.DataFrame(), sheet={})
R = offside.BALL_RADIUS_M


def _read(ball_x, home_x, away_x, team=10, period=1, reach=None, carrier=None) -> pd.DataFrame:
    """One frame: home ids 1.., away ids 11..; the home team attacks +x in period 1 and -x in 2.
    `reach` adds a body's extent either side of each tracked point, by player id; `carrier` is the
    player on the ball."""
    frame = pd.DataFrame({"frame_id": [0], "ball_x": [ball_x],
                          "ball_poss_team_id": pd.array([team], dtype="Int64")})
    if carrier is not None:
        frame["ball_poss_player_id"] = pd.array([carrier], dtype="Int64")
    players = pd.DataFrame(
        [{"frame_id": 0, "period": period, "player_id": i + 1, "team": "home", "x": x}
         for i, x in enumerate(home_x)]
        + [{"frame_id": 0, "period": period, "player_id": i + 11, "team": "away", "x": x}
           for i, x in enumerate(away_x)])
    if reach:
        r = players.player_id.map(reach).fillna(0.0)
        players = players.assign(x_min=players.x - r, x_max=players.x + r)
    return offside.positions(frame, players, MATCH).set_index("player_id")


def _both(ball_x, home_x, away_x, **kw):
    """The same situation in both directions of play: period 1 as given, period 2 mirrored."""
    first = _read(ball_x, home_x, away_x, **kw)
    second = _read(-ball_x, [-x for x in home_x], [-x for x in away_x], period=2, **kw)
    return first, second


def _offside(g: pd.DataFrame) -> list[int]:
    return g.index[g.offside.to_numpy()].tolist()


def test_past_the_second_last_defender_the_ball_sets_the_line():
    """FIFA 5: the carrier has beaten the second-last defender, so for his team-mates the line is
    the ball's leading part, and only who is ahead of it is offside."""
    for g, s in zip(_both(30.0, [29.0, 30.05, 31.0], [50.0, 20.0, 10.0]), (1, -1)):
        assert _offside(g) == [3] and (g.line_by == "ball").all()
        assert np.allclose(g.line_x, s * (30.0 + R))


def test_the_ball_counts_at_its_leading_part_not_its_centre():
    """An attacker 5 cm past the ball's centre is still level with or behind its front."""
    for g in _both(10.0, [10.05, 10.2], [50.0, -3.0, -5.0]):
        assert _offside(g) == [2]


def test_in_his_own_half_no_one_is_offside_and_the_halfway_line_sets_it():
    """FIFA 4: beyond the second-last defender and the ball, but in the attacker's own half."""
    for g in _both(-20.0, [-5.0, -1.0], [50.0, -10.0, -15.0]):
        assert _offside(g) == [] and (g.line_by == "halfway").all() and (g.line_x == 0).all()


def test_level_with_the_second_last_defender_or_the_last_two_is_onside():
    for g in _both(0.0, [20.0, 20.05], [50.0, 20.0, 5.0]):
        assert _offside(g) == [2] and (g.line_by == "defender").all()
    for g in _both(0.0, [30.0], [30.0, 30.0, 5.0]):
        assert _offside(g) == []


def test_the_goalkeeper_is_one_more_defender():
    """FIFA 7: the keeper out of his goal as the second-last sets the line; FIFA 8: as the
    third-last he changes nothing."""
    for g in _both(0.0, [26.0], [20.0, 45.0, 25.0]):     # a defender at 45, the keeper at 25
        assert _offside(g) == [1] and g.sets_line.loc[13]
    for g in _both(0.0, [40.0], [50.0, 45.0, 30.0]):     # defenders at 50 and 45, keeper at 30
        assert _offside(g) == []


def test_several_attackers_can_be_in_an_offside_position_at_once():
    """FIFA 23."""
    for g in _both(0.0, [30.0, 31.0, 32.0, 10.0], [50.0, 29.0, 5.0]):
        assert _offside(g) == [1, 2, 3]


def test_a_body_moves_the_line_and_the_positions_where_the_tracked_points_would_not():
    """Law 11 reads the furthest part that counts: a boot 0.6 m past player 1's tracked point puts
    player 1 beyond a line the defender's own body sets 0.3 m deeper, in both directions."""
    reach = {1: 0.6, 11: 0.4, 12: 0.3, 13: 0.4}
    for g, s in zip(_both(0.0, [19.8, 10.0], [50.0, 20.0, 15.0], reach=reach), (1, -1)):
        assert g.offside.loc[1] and g.sets_line.loc[12]
        assert np.allclose(g.line_x, 20.3 * s) and np.isclose(g.front_x.loc[1], 20.4 * s)
    points = _read(0.0, [19.8, 10.0], [50.0, 20.0, 15.0])
    assert not points.offside.loc[1]


def test_the_player_on_the_ball_is_not_judged():
    """Law 11 judges the team-mates of whoever plays the ball: the carrier past the second-last
    defender, his body ahead of the ball's front, is not in an offside position on his own play."""
    for g in _both(30.0, [30.3, 10.0], [50.0, 20.0, 5.0], carrier=1):
        assert _offside(g) == []


def test_past_the_line_by_less_than_level_m_is_level():
    """A tie stored as float32 moves by micrometres: under LEVEL_M past the line is level."""
    for g in _both(10.0, [10.0 + R + 5e-5, 10.0 + R + 3e-4], [50.0, -3.0, -5.0]):
        assert _offside(g) == [2]


def test_judged_holds_every_frame_to_the_pass():
    """Law 11 looks at the pass: a runner behind the line at the pass stays onside past it later,
    a player past it at the pass stays offside back behind it, and a frame before any touch is not
    read; live, frame by frame, the two would swap."""
    frames = pd.DataFrame({"frame_id": [0, 1, 5], "ball_x": [0.0, 0.0, 12.0]})
    home = {0: (19.0, 21.0, 0.0), 1: (19.0, 21.0, 0.0), 5: (25.0, 15.0, 2.0)}
    players = pd.DataFrame(
        [{"frame_id": f, "period": 1, "player_id": i + 1, "team": "home", "x": x}
         for f, xs in home.items() for i, x in enumerate(xs)]
        + [{"frame_id": f, "period": 1, "player_id": 11 + i, "team": "away", "x": x}
           for f in home for i, x in enumerate((50.0, 20.0))])
    touches = pd.DataFrame({"frame": [1], "team_id": [10], "kind": ["touch"], "player_id": [3]})
    out = offside.judged(frames, players, MATCH, touches)
    assert sorted(out.frame_id.unique()) == [1, 5] and (out.judged_at == 1).all()
    assert _offside(out[out.frame_id == 5].set_index("player_id")) == [2]
    live = offside.positions(frames.assign(ball_poss_team_id=pd.array([10] * 3, dtype="Int64")),
                             players, MATCH)
    assert live.player_id[(live.frame_id == 5) & live.offside].tolist() == [1]


def test_judged_does_not_judge_the_player_who_touched_the_ball():
    frames = pd.DataFrame({"frame_id": [3], "ball_x": [30.0]})
    players = pd.DataFrame({"frame_id": 3, "period": 1, "player_id": [1, 11, 12],
                            "team": ["home", "away", "away"], "x": [30.3, 50.0, 20.0]})
    touches = pd.DataFrame({"frame": [3], "team_id": [10], "kind": ["touch"], "player_id": [1]})
    assert not offside.judged(frames, players, MATCH, touches).offside.any()


def test_the_judged_team_is_the_one_the_caller_names():
    """The team of whoever played the ball: the same frame read for the away team."""
    g = _read(-3.0, [-45.0, -28.0, -20.0, 10.0], [-30.0, -5.0, -40.0], team=20)
    assert _offside(g) == [11, 13] and g.sets_line.loc[2] and np.allclose(g.line_x, -28.0)


def test_a_frame_with_no_team_judged_is_skipped():
    g = _read(0.0, [30.0], [50.0, 20.0], team=pd.NA)
    assert g.empty


def test_a_frame_after_a_sending_off_is_read_the_same_way():
    g = _read(0.0, [22.0], [25.0, 20.0])
    assert g.offside.loc[1] and g.sets_line.loc[12] and np.allclose(g.line_x, 20.0)


def _moments(*rows: tuple[int, int, str], n: int = 60) -> np.ndarray:
    return offside.moments(pd.DataFrame(rows, columns=["frame", "team_id", "kind"]), n)


@pytest.mark.parametrize("what", ["a rebound off the frame", "a deflection", "a save"])
def test_the_moment_holds_through_a_rebound_a_deflection_or_a_save(what):
    """FIFA 14 and 15, Law 11.2: the position was judged at the shot. A rebound off the frame is
    no touch at all; a deflection or a save by an opponent keeps the shot's moment."""
    rows = [(10, 1, "touch")] + ([] if "frame" in what else [(20, 2, "deflection")])
    m = _moments(*rows)
    assert m[25] == 0 and m[5] == -1


def test_an_opponents_deliberate_play_ends_the_moment_and_starts_his_teams():
    """FIFA 9: received from an opponent who played it, no one of the first team is judged."""
    m = _moments((10, 1, "touch"), (20, 2, "touch"))
    assert m[15] == 0 and m[25] == 1


def test_every_touch_by_a_team_mate_starts_a_moment_an_accidental_one_included():
    """The IFAB's answers: the position is judged at the last touch by a team-mate, whether it was
    a pass or a ball that only brushed him."""
    m = _moments((10, 1, "touch"), (20, 1, "deflection"), (30, 1, "touch"))
    assert (m[15], m[25], m[35]) == (0, 1, 2)


def test_a_deflection_with_no_moment_running_starts_none():
    """A header no event holds, before any play of the window: whose position it would judge
    depends on who takes the ball, so nothing is read until someone plays it."""
    m = _moments((10, 2, "deflection"), (30, 1, "touch"))
    assert (m[10:30] == -1).all() and m[35] == 1


def test_nothing_is_read_from_a_stop_to_the_first_touch_after_it():
    """FIFA 16, 18 and 19, Law 11.3: out of play, then a throw-in, a goal kick or a corner kick
    that the receiver takes directly: no moment until his touch, and his touch is the next one."""
    m = _moments((10, 1, "touch"), (20, 1, "stop"), (32, 1, "touch"))
    assert m[15] == 0 and (m[20:32] == -1).all() and m[40] == 2


def test_a_free_kick_is_judged_at_the_kick():
    """FIFA 17 and 20: offside applies to a free kick, the kick being the team-mate's play."""
    m = _moments((10, 2, "touch"), (20, 1, "stop"), (28, 1, "touch"), (35, 1, "touch"))
    assert (m[20:28] == -1).all() and m[30] == 2 and m[40] == 3


def _touch_rows(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=offside.TOUCH_COLUMNS)


def test_the_layer_holds_from_a_pass_to_the_next_touch_and_reads_live_otherwise():
    """The viewer's reading: live on every frame, except from a pass to anyone's next touch, which
    reads the pass's frame and is marked "pass" after it; a clearance reads live."""
    t = _touch_rows((10, 10, "touch", 1, "receive"), (20, 10, "touch", 1, "pass"),
                    (30, 10, "touch", 2, "receive"), (40, 10, "touch", 2, "clearance"))
    at, read, held = offside.reading(t, 60)
    assert (read[20:30] == 20).all() and (read[30:] == np.arange(30, 60)).all()
    assert held[20] is None and set(held[21:30]) == {"pass"} and set(held[30:]) == {None}
    assert (at[20:30] == 1).all() and at[30] == 2 and at[45] == 3 and at[5] == -1


def test_a_shot_holds_as_a_shot_a_free_kick_as_a_pass_and_a_stop_ends_the_hold():
    t = _touch_rows((10, 10, "touch", 1, "shot"), (15, -1, "stop", -1, "stop"),
                    (20, 10, "touch", 3, "free_kick"), (26, 10, "touch", 4, "receive"))
    at, read, held = offside.reading(t, 40)
    assert set(held[11:15]) == {"shot"} and (read[10:15] == 10).all()
    assert (at[15:20] == -1).all() and (read[15:20] == np.arange(15, 20)).all()
    assert set(held[21:26]) == {"pass"} and (read[20:26] == 20).all() and held[26] is None


def test_touches_take_each_possession_its_play_a_free_kick_and_every_stop():
    """A possession starts with a touch, and ends with one in a pass, a shot or a clearance; a pass
    played first time goes after its receive; a free kick is a touch by the kicking team's player
    nearest the ball where play resumed, the possession's own team after a reception; the ball out
    of play is a stop."""
    pp = pd.DataFrame({"frame_start": [12, 20, 31], "frame_end": [18, 20, 35],
                       "player_id": [1, 2, 11], "team_id": [10, 10, 20],
                       "end_type": ["pass", "pass", "possession_loss"],
                       "start_type": ["pass_reception", "pass_reception", "free_kick_reception"]})
    in_play = np.r_[np.ones(25, bool), np.zeros(5, bool), np.ones(10, bool)]
    frames = pd.DataFrame({"frame_id": np.arange(40), "ball_x": 0.0, "ball_y": 0.0})
    players = pd.DataFrame({"frame_id": 30, "player_id": [1, 11, 12],
                            "team": ["home", "away", "away"], "x": [0.5, 3.0, 1.0], "y": 0.0})
    t = offside.touches(pp, in_play, frames, players, MATCH)
    assert list(zip(t.frame, t.play, t.player_id, t.team_id)) == [
        (12, "receive", 1, 10), (18, "pass", 1, 10), (20, "receive", 2, 10), (20, "pass", 2, 10),
        (25, "stop", -1, -1), (30, "free_kick", 12, 20), (31, "receive", 11, 20)]
    assert offside.moments(t, 40)[30] == 5


# ── the layer ───────────────────────────────────────────────────────────────────────────────────

def _scene(bodies: dict | None = None, imputed: frozenset = frozenset(), outcome="successful",
           target: int = 2):
    """A match of 41 frames, all in play: home attacks +x. Player 1 passes at frame 10 to player 2,
    who receives it at 20. The away defender 12 stands at 20 m and the keeper 11 deeper; the ball
    is at 0 m at the pass and player 1 at 25 m, past the line, where only his being the passer
    keeps him out. Player 3, behind the line at the pass (19.8 m), runs past it to 25 m by frame
    15; player 4, past it at the pass (22 m), drops back to 18 m by 15. `bodies` gives a player's
    reach either side of his point, `imputed` the bodies with no pose; `outcome` and `target` are
    the pass's as the provider labels them."""
    from trackviz.scene import Scene
    f = np.arange(41)
    ramp = np.clip((f - 10) / 5, 0, 1)
    x = {1: np.full(41, 25.0), 2: np.full(41, 10.0), 3: 19.8 + 5.2 * ramp, 4: 22 - 4 * ramp,
         11: np.full(41, 50.0), 12: np.full(41, 20.0), 13: np.full(41, 5.0)}
    players = pd.concat([pd.DataFrame({"frame_id": f, "period": 1, "player_id": pid,
                                       "team": "home" if pid < 10 else "away", "x": xs,
                                       "y": float(pid)}) for pid, xs in x.items()])
    players = players.sort_values("frame_id", kind="stable", ignore_index=True)
    if bodies is not None:
        reach = players.player_id.map(bodies).fillna(0.0)
        players = players.assign(x_min=players.x - reach, x_max=players.x + reach,
                                 imputed=players.player_id.isin(imputed))
    frames = pd.DataFrame({"frame_id": f, "period": 1, "ball_x": np.where(f < 10, 0.0, f - 10.0),
                           "ball_y": 0.0, "clock_s": f / 10}).set_index("frame_id", drop=False)
    ev = pd.DataFrame({"event_type": "player_possession", "event_id": ["1_1", "1_2"],
                       "frame_start": [5, 20], "frame_end": [10, 30], "player_id": [1, 2],
                       "team_id": 10, "end_type": ["pass", None],
                       "start_type": ["pass_reception", "pass_reception"],
                       "pass_outcome": [outcome, None], "player_targeted_id": [target, None]})
    phases = pd.DataFrame({"frame_start": [0], "frame_end": [40], "team_in_possession_id": [10]})
    return Scene(MATCH, frames, players, ev, pd.DataFrame(), phases)


def _outputs(scene, frame, **options) -> dict[str, list]:
    from trackviz import layers
    ctx = scene.at(frame)
    out = layers.run(layers.get("offside", **options), ctx)
    by = {}
    for o in out:
        by.setdefault(f"{type(o).__name__} {o.style}", []).append(o)
    return by


def test_held_from_the_pass_a_runner_who_goes_past_later_is_not_in_an_offside_position():
    """At frame 15 player 3 stands past the line and player 4 behind it, but the pass found them
    the other way round: the layer rings 4 and not 3, the line where the defender stood at the
    pass, and says so in its title; live, every frame read on itself, it is the other way round."""
    from trackviz import layers
    scene = _scene()
    held = _outputs(scene, 15)
    (rings,) = [o for o in held["PerPlayer offside_position"] if o.values.dtype == bool]
    assert rings.values.index.tolist() == [4]
    (line,) = [m for m in held["Marks offside_line"][0].marks if m.kind == "line"]
    assert np.allclose(line.xy[:, 0], 20.0) and np.allclose(line.xy[:, 1], [-34.0, 34.0])
    (fronts,) = held["Marks offside_position"]
    assert [float(m.xy[0, 0]) for m in fronts.marks] == [22.0]
    assert line.text == "As judged at the pass" and held["Marks offside_line"][0].heading
    assert not [m for m in held["Marks offside_line"][0].marks if m.kind == "label"]
    tagged = _outputs(scene, 15, tags=True)["Marks offside_line"][0]
    assert [m.text for m in tagged.marks if m.kind == "label"] == ["At the pass"]
    assert layers.get("offside").title(scene.at(15)).endswith("at the pass")
    live = _outputs(scene, 15, held=False)
    assert live["PerPlayer offside_position"][0].values.index.tolist() == [3]


def test_the_player_who_played_the_ball_is_not_judged_and_is_ringed_while_it_is_in_flight():
    """The passer, 5 m past the line at the pass, is not judged on his own play; the second-last
    defender's ring is the line's colour. With the ball in flight the tokens ring no one, so the
    layer rings the passer in their ink; on a frame read live they ring the carrier themselves."""
    from trackviz.viz.players import on_the_ball
    scene = _scene()
    held = _outputs(scene, 15)
    assert 1 not in held["PerPlayer offside_position"][0].values.index
    assert held["PerPlayer offside_line"][0].values.index.tolist() == [12]
    assert on_the_ball(scene.at(15)) is None and on_the_ball(scene.at(7)) == 1
    assert held["PerPlayer ink"][0].values.to_dict() == {1: True}
    assert "PerPlayer ink" not in _outputs(scene, 7)
    assert "PerPlayer ink" not in _outputs(scene, 15, held=False)


def test_each_element_comes_off_by_its_keyword_and_a_player_carries_one_word():
    """Every element of a held frame goes by its own keyword; the tags, off by default since the
    legend keys every mark, leave out the receiver the provider called offside, who carries the
    provider's word alone."""
    scene = _scene(outcome="offside")
    full = _outputs(scene, 15, tags=True)
    for word, key in {"line": "Marks offside_line", "setter": "PerPlayer offside_line",
                      "positions": "Marks offside_position", "carrier": "PerPlayer ink"}.items():
        assert key in full and key not in _outputs(scene, 15, tags=True, **{word: False})

    def kind(by: dict, dtype: type) -> list[dict]:
        return [o.values.to_dict() for o in by.get("PerPlayer offside_position", [])
                if o.values.dtype == dtype]

    assert kind(full, object) == [{4: "Offside position"}, {2: "Called offside"}]
    assert kind(full, bool) == [{4: True}]
    assert kind(_outputs(scene, 15, positions=False), bool) == []
    assert kind(_outputs(scene, 15), object) == [{2: "Called offside"}]
    assert kind(_outputs(scene, 15, tags=True, called=False), object) == [{4: "Offside position"}]
    called_on_4 = _outputs(_scene(outcome="offside", target=4), 15, tags=True)
    assert kind(called_on_4, object) == [{4: "Called offside"}]


def test_bodies_set_the_line_and_the_positions_and_an_imputed_one_dashes_what_it_sets():
    """Player 3's boot 0.6 m past his point puts him past the defender's body, 0.3 m past his own
    point, at the pass, where by the points he was onside; with the defender's body imputed the
    line and his ring are dashed, as not real."""
    reach = {3: 0.6, 12: 0.3}
    held = _outputs(_scene(bodies=reach), 15)
    assert held["PerPlayer offside_position"][0].values.index.tolist() == [3, 4]
    (line,) = [m for m in held["Marks offside_line"][0].marks if m.kind == "line"]
    assert np.allclose(line.xy[:, 0], 20.3)
    assert held["Marks offside_line"][0].provenance == "derived"
    dashed = _outputs(_scene(bodies=reach, imputed=frozenset({12})), 15)
    assert dashed["Marks offside_line"][0].provenance == "estimated"
    assert dashed["PerPlayer offside_line"][0].provenance == "estimated"


def test_extents_put_bodies_on_the_tracking_s_clock():
    """Two players' bodies on pose frames 0 to 5. Tracking frame 0 is pose frame 0 itself; frame 1
    lies half way from pose frame 2 to 3 and reads both halves, imputed where either body is
    estimated; frame 2 is pose frame 5. A frame before the first pose frame reads the first."""
    x = np.arange(6.0)
    extent = np.stack([np.c_[x, x + 1], np.c_[x + 10, x + 11]], 1)
    estimated = np.zeros((6, 2), bool)
    estimated[3, 1] = True
    t = offside.extents(np.array([0, 1, 2]), 0, extent, estimated, [7, 8])
    assert t.frame_id.tolist() == [0, 0, 1, 1, 2, 2] and t.player_id.tolist() == [7, 8] * 3
    assert t.x_min.tolist() == [0, 10, 2.5, 12.5, 5, 15]
    assert t.x_max.tolist() == [1, 11, 3.5, 13.5, 6, 16]
    assert t.imputed.tolist() == [False, False, False, True, False, False]
    early = offside.extents(np.array([1]), 3, extent, estimated, [7, 8])
    assert early.x_min.tolist() == [0, 10]


def _cached(scene, reach: dict, imputed: frozenset = frozenset()):
    """`scene` with its bodies cached as the 3D viewer's build caches them (`Scene.bodies`): each
    player's extent `reach` either side of his tracked point."""
    p = scene.players
    r = p.player_id.map(reach).fillna(0.0)
    scene.__dict__["bodies"] = pd.DataFrame({
        "frame_id": p.frame_id, "player_id": p.player_id,
        "x_min": (p.x - r).astype("float32"), "x_max": (p.x + r).astype("float32"),
        "imputed": p.player_id.isin(imputed)})
    return scene


def test_the_layer_reads_the_bodies_a_match_has_cached_and_a_moved_body_goes_with_its_player():
    """The match's cached bodies set the line and the positions as the bodies the players carry
    do: player 3 past the line at the pass by his boot, the line dashed by the defender's imputed
    body, and with `bodies` off the points alone. On a frame read live with player 3 moved from
    25 m to 20 m, his body goes with him: its front 0.6 m past his point puts him past the
    defender's body, where his point would not, his ring drawn as moved; moved to 15 m, it puts
    him behind it, where a body left at 25 m would not."""
    from trackviz import layers
    scene = _cached(_scene(), {3: 0.6, 12: 0.3}, frozenset({12}))
    held = _outputs(scene, 15)
    assert held["PerPlayer offside_position"][0].values.index.tolist() == [3, 4]
    assert held["Marks offside_line"][0].provenance == "estimated"
    assert _outputs(scene, 15, bodies=False)["PerPlayer offside_position"][0].values.index \
        .tolist() == [4]

    def rings(x: float, **options) -> list:
        live = scene.at(15)
        players = live.players.assign(x=np.where(live.players.player_id == 3, x,
                                                 live.players.x))
        moved = layers.Context(MATCH, live.frame, players, live.events, frozenset({3}), scene)
        return [(o.values.index.tolist(), o.provenance)
                for o in layers.run(layers.get("offside", **options), moved)
                if isinstance(o, layers.PerPlayer) and o.style == "offside_position"]

    assert rings(20.0) == [([3], "moved")] and rings(20.0, bodies=False) == []
    assert rings(15.0) == []


def test_a_pass_the_provider_labelled_offside_tags_its_receiver_but_not_on_a_moved_frame():
    scene = _scene(outcome="offside")
    held = _outputs(scene, 15, tags=False)
    (called,) = [o for o in held["PerPlayer offside_position"] if o.values.dtype == object]
    assert called.values.to_dict() == {2: "Called offside"}
    assert called.provenance == "provider model"
    from trackviz import layers
    moved = layers.run(layers.get("offside"), scene.at(15, moved=frozenset({3})))
    assert not any(isinstance(o, layers.PerPlayer) and "Called offside" in o.values.tolist()
                   for o in moved)


def test_before_any_touch_nothing_is_drawn_and_the_title_says_why():
    from trackviz import layers
    scene = _scene()
    (empty,) = layers.run(layers.get("offside"), scene.at(3))
    assert isinstance(empty, layers.Marks) and empty.marks == ()
    assert layers.get("offside").title(scene.at(3)) == (
        "No offside positions until a team plays the ball")
    with pytest.raises(ValueError, match="Scene"):
        layers.get("offside").compute(layers.Context(MATCH, scene.frames.loc[15],
                                                     scene.between(15, 15)))


@requires_data
def test_on_a_real_frame_the_judged_team_is_the_last_touchs_not_the_trackings():
    """Klimala's goal: at 28183 Hollman's pass of 28168 is in flight and the tracking's own
    possession names Adelaide United; the layer judges Sydney FC, held from that pass, with the
    defender Vriends setting the line."""
    from trackviz import layers
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28183)
    at, read, _ = scene.offside_reading
    touch = scene.touches.iloc[at[28183]]
    assert touch.team_id == scene.match.team_ids["home"] and read[28183] == 28168
    assert scene.frames.loc[28183, "ball_poss_team_id"] == scene.match.team_ids["away"]
    by = {f"{type(o).__name__} {o.style}": o for o in layers.run(layers.get("offside"), ctx)}
    assert by["PerPlayer offside_line"].values.index.tolist() == [26766]
    assert layers.get("offside").title(ctx).endswith("at the pass")


@requires_data
def test_it_matches_a_frame_by_frame_reading_of_the_law_on_a_real_match():
    """On 500 frames of 1996435: the line is the furthest along the attack of the second-last
    defender, the ball's leading part and the halfway line, and an attacker other than the one on
    the ball is offside past it."""
    mid = 1996435
    match = sc.read_match(mid)
    frames, players = sc.read_tracking(mid, match=match)
    out = offside.positions(frames, players, match)
    by_frame = frames.set_index("frame_id")
    rng = np.random.default_rng(0)
    for f in rng.choice(out.frame_id.unique(), 500, replace=False):
        g, fr = out[out.frame_id == f], by_frame.loc[f]
        home_on_ball = fr.ball_poss_team_id == match.team_ids["home"]
        home_right = match.play_direction[int(fr.period) - 1] == "left_to_right"
        s = 1.0 if home_right == home_on_ball else -1.0
        attack = g[g.team == ("home" if home_on_ball else "away")]
        defender = np.sort(s * g[g.team != attack.team.iloc[0]].x.to_numpy())[-2]
        line = max(defender, s * fr.ball_x + R, 0.0)
        on_ball = attack.player_id.eq(fr.ball_poss_player_id).fillna(False)
        expected = attack.player_id[(s * attack.x > line + offside.LEVEL_M) & ~on_ball]
        assert sorted(g.player_id[g.offside]) == sorted(expected), f
        assert g.sets_line.sum() == 1 and np.allclose(s * g.line_x, line), f
