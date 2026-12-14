"""passing_options.py: the provider's options as the viewer draws them, on a frame built by hand.
A lane runs from the player on the ball to each option, as wide as its xThreat against the scale to
the power 0.75 and as solid as its xPass; the safest and the most dangerous are edged; the
output's table offers each option's values and the columns the keywords add; an option holds for
HOLD frames; on a moved frame no provider value is offered and the xC is; each keyword of the
layer adds what it says, off by default; and the scale is the 99th percentile of every option in
the data, recomputed here from the raw files."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, passing_options
from trackviz.io import Match

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2, 3, 4, 11, 12], "position": ["CM"] * 6}), {})
PLAYERS = pd.DataFrame({"frame_id": 50, "player_id": [1, 2, 3, 4, 11, 12],
                        "team": ["home"] * 4 + ["away"] * 2,
                        "x": [0.0, 15.0, -10.0, 30.0, 8.0, 20.0],
                        "y": [0.0, 10.0, -15.0, -5.0, 2.0, 8.0], "vx": 0.0, "vy": 0.0})
FRAME = pd.Series({"frame_id": 50, "period": 1, "ball_x": 0.5, "ball_y": 0.0})


def _options(**changes) -> pd.DataFrame:
    """Three options of player 1's possession: 2 the safest, 4 the most dangerous."""
    o = pd.DataFrame({"event_type": "passing_option", "frame_start": 45, "frame_end": 55,
                      "player_id": [2, 3, 4], "player_in_possession_id": 1,
                      "xthreat": [0.01, 0.002, 0.08], "xpass_completion": [0.95, 0.80, 0.40],
                      "peak_passing_option_frame": [50, 47, 52],
                      "dangerous": [False, False, True], "difficult_pass_target": [False, False,
                                                                                    True],
                      "predicted_passing_option": True, "targeted": [False, False, True],
                      "received": [False, False, True],
                      "furthest_line_break": [None, None, "last"],
                      "furthest_line_break_type": [None, None, "through"],
                      "associated_off_ball_run_subtype": [None, None, "behind"]})
    for k, v in changes.items():
        o[k] = v
    return o


def _ctx(options: pd.DataFrame | None = None, moved: frozenset = frozenset(),
         scene: object = None) -> layers.Context:
    ev = _options() if options is None else options
    return layers.Context(MATCH, FRAME, PLAYERS, ev, moved, scene)


def _lanes(ctx, **kw):
    return layers.run(layers.get("passing_options", xc=False, scale=0.1, **kw), ctx)


def test_each_lane_is_as_wide_as_its_threat_and_as_solid_as_its_xpass():
    (out,) = _lanes(_ctx())
    p = out.pairs
    assert list(zip(p.from_id, p.to_id)) == [(1, 2), (1, 3), (1, 4)]
    assert p.value.to_numpy() == pytest.approx((np.array([0.01, 0.002, 0.08]) / 0.1) ** 0.75)
    assert p.strength.to_numpy() == pytest.approx([0.95, 0.80, 0.40])
    assert list(p.edge) == ["accent", "", "pressure"]
    assert list(p.label) == ["Safest", "", "Most dangerous"]
    assert out.key == {f"xT {x:.2f}": pytest.approx(min(x / 0.1, 1) ** 0.75)
                       for x in (0.01, 0.05, 0.10)}
    assert out.provenance == "provider model" and out.style == "options"


def test_the_table_offers_each_options_values_and_the_columns_the_keywords_add():
    (out,) = _lanes(_ctx())
    assert out.table == {"xT": ".3f", "xPass": ".0%"}
    assert out.pairs["xT"].to_numpy() == pytest.approx([0.01, 0.002, 0.08])
    assert out.pairs["xPass"].to_numpy() == pytest.approx([0.95, 0.80, 0.40])
    lanes, _ = _lanes(_ctx(), outcome=True, runs=True)
    assert list(lanes.table) == ["xT", "xPass", "Outcome", "Run"]
    assert list(lanes.pairs["Outcome"]) == ["Not used", "Not used", "Received"]
    assert list(lanes.pairs["Run"]) == ["", "", "Behind"]
    # what came of each option says it as a run's does, a target missed included
    aimed = _ctx(_options(targeted=[True, False, True], received=[False, False, True]))
    lanes, _ = _lanes(aimed, outcome=True)
    assert list(lanes.pairs["Outcome"]) == ["Targeted", passing_options.NOT_TARGETED, "Received"]


def test_one_option_both_safest_and_most_dangerous_is_edged_half_and_half():
    (out,) = _lanes(_ctx(_options(xpass_completion=[0.5, 0.4, 0.9])))
    assert list(out.pairs.edge) == ["", "", "accent|pressure"]
    assert list(out.pairs.label) == ["", "", "Safest and most dangerous"]
    (plain,) = _lanes(_ctx(), edges=False)
    assert "edge" not in plain.pairs and "label" not in plain.pairs


def test_an_option_holds_eight_frames_and_one_off_the_frame_is_left_out():
    over = SimpleNamespace(events=_options(frame_start=40, frame_end=41))     # held to 48
    assert len(passing_options.live(_ctx(over.events, scene=over))) == 0
    held = SimpleNamespace(events=_options(frame_start=43, frame_end=44))     # held to 51
    assert len(passing_options.live(_ctx(held.events, scene=held))) == 3
    gone = _options(player_id=[2, 3, 973077])
    assert list(passing_options.live(_ctx(gone)).player_id) == [2, 3]


def test_the_keywords_add_what_the_table_says_each_off_by_default():
    assert len(_lanes(_ctx())) == 1
    lanes, heads, rings, badges = _lanes(_ctx(), thresholds="dangerous", outcome=True,
                                         line_breaks=True, runs=True)
    assert [m.kind for m in heads.marks] == ["line", "line", "polygon"]
    assert list(rings.values.index) == [4] and rings.values.all()
    assert [m.text for m in badges.marks] == ["Last line, through"]
    assert badges.marks[0].xy[0] == pytest.approx([15.0, -2.5])
    assert (lanes.pairs["Outcome"].iat[2], lanes.pairs["Run"].iat[2]) == ("Received", "Behind")
    (faded,) = _lanes(_ctx(), moment=True)
    assert faded.pairs.strength.to_numpy() == pytest.approx([0.95, 0.80 * 0.4, 0.40 * 0.4])
    with pytest.raises(ValueError, match="thresholds"):
        layers.get("passing_options", thresholds="risky")


def test_an_arrowhead_points_along_its_lane_short_of_the_option():
    (_, heads) = _lanes(_ctx(), thresholds="difficult_pass_target")
    tri = heads.marks[2].xy
    lane = np.array([30.0, -5.0]) - np.array([0.0, 0.0])
    u = lane / np.hypot(*lane)
    assert tri[0] == pytest.approx(np.array([30.0, -5.0]) - u * passing_options.HEAD_GAP_M)
    assert np.dot(tri[0] - (tri[1] + tri[2]) / 2, u) == pytest.approx(passing_options.HEAD_M[0])


def test_on_a_moved_frame_no_provider_value_is_offered_and_the_xc_is():
    pytest.importorskip("accessible_space")
    out = layers.run(layers.get("passing_options", outcome=True, line_breaks=True, runs=True),
                     _ctx(moved=frozenset({3})))
    assert len(out) == 1
    p = out[0].pairs
    assert out[0].provenance == "moved" and out[0].table == {"xC": ".0%"}
    assert (p.value == passing_options.MOVED_VALUE).all() and "xT" not in p and "xPass" not in p
    assert set(p.edge) <= {"accent", ""} and (p.edge == "accent").sum() == 1
    assert p.strength.between(0, 1).all() and p["xC"].between(0, 1).all()


def test_a_moved_frame_keeps_the_title_and_the_layer_says_what_it_leaves_out():
    """The title names the options alone, on a real frame and on a moved one; on a moved frame
    `absent` names the provider's two values, and its flags and outcomes when a keyword asked for
    them, and the credit names the options alone. On a real frame, and with no option live,
    nothing is left out and the credit is the layer's whole one, as for a layer that says
    nothing."""
    plain = layers.get("passing_options", xc=False)
    asked = layers.get("passing_options", xc=False, outcome=True)
    moved = _ctx(moved=frozenset({3}))
    assert plain.title(_ctx()) == plain.title(moved) == "Passing options"
    assert plain.absent(moved) == ("xT and xPass by SkillCorner",)
    assert asked.absent(moved) == ("xT and xPass by SkillCorner",
                                   "SkillCorner's flags and outcomes")
    assert plain.absent(_ctx()) == () == asked.absent(_ctx())
    assert plain.absent(_ctx(_options().iloc[:0], moved=frozenset({3}))) == ()
    whole = "Passing options, xThreat and xPass by SkillCorner"
    assert plain.credit_on(_ctx()) == plain.credit() == whole
    assert plain.credit_on(moved) == "Passing options by SkillCorner"
    assert layers.get("passing_options").credit_on(moved) == (
        "Passing options by SkillCorner, xC by accessible-space")
    regions = layers.get("dominant_regions")
    assert regions.absent(moved) == () and regions.credit_on(moved) == regions.credit()


def test_the_xc_joins_the_providers_values_in_the_table():
    pytest.importorskip("accessible_space")
    (out,) = layers.run(layers.get("passing_options", scale=0.1), _ctx())
    assert list(out.table) == ["xT", "xPass", "xC"] and out.pairs["xC"].between(0, 1).all()


@requires_data
def test_the_scale_is_the_99th_percentile_of_every_option_in_the_data():
    from trackviz.io import skillcorner as sc
    xt = pd.concat([pd.read_csv(sc.match_file(m, "dynamic_events.csv"),
                                usecols=["event_type", "xthreat"], low_memory=False)
                    .query("event_type == 'passing_option'")["xthreat"].dropna()
                    for m in sc.match_ids()])
    assert passing_options.xthreat_scale() == pytest.approx(np.percentile(xt, 99), abs=1e-12)
    assert passing_options.xthreat_scale() == passing_options.xthreat_scale()
