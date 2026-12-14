"""possession.py: the pressure on the player on the ball as a ring by the band taken by the frame,
the start's until his last touch and the end's on it, keyed by the band's words; his row of the
table with his options and the EPV asked for; nothing offered on a moved frame; and on a real
frame every value the provider's own row."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, possession
from trackviz.io import Match

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1], "jersey_number": [9], "position": ["CF"]}), {})


def _ctx(frame, moved=frozenset(), **row):
    """Player 1 on the ball from frame 10 to 20, low pressure at the start and very high at the
    end, the space constraint hard at the start, unless `row` says otherwise."""
    pp = {"event_type": "player_possession", "player_id": 1, "frame_start": 10, "frame_end": 20,
          "overall_pressure_start_id": 2.0, "overall_pressure_end_id": 5.0,
          "space_constraint_start_id": 4.0, "n_passing_options": 3.0,
          "possession_epv_total": 0.0040, "pass_epv_total": 0.0110} | row
    players = pd.DataFrame({"frame_id": frame, "player_id": [1], "team": "home", "x": 0.0,
                            "y": 0.0})
    ev = pd.DataFrame([pp])
    return layers.Context(MATCH, pd.Series({"frame_id": frame}), players,
                          ev[(ev.frame_start <= frame) & (frame <= ev.frame_end)], moved)


def test_the_ring_reads_the_band_taken_by_the_frame():
    """Low at the start, a quarter of the ring's width, until the last touch, where the end's very
    high takes it; a measure the provider gives at the start only keeps it there."""
    (out,) = layers.run(layers.get("possession"), _ctx(15))
    assert out.values.to_dict() == {1: 0.25} and out.vmax == 1.0 and out.style == "pressure"
    assert dict(out.key) == {"Low": 0.25, "Medium": 0.5, "High": 0.75, "Very high": 1.0}
    (out,) = layers.run(layers.get("possession"), _ctx(20))
    assert out.values.to_dict() == {1: 1.0}
    (out,) = layers.run(layers.get("possession", pressure="space_constraint"), _ctx(20))
    assert out.values.to_dict() == {1: 0.75}
    assert dict(out.key) == {"Easy": 0.25, "Medium": 0.5, "Hard": 0.75, "Very hard": 1.0}


def test_no_pressure_draws_no_ring_and_a_missing_band_none_either():
    (out,) = layers.run(layers.get("possession"), _ctx(15, overall_pressure_start_id=1.0))
    assert out.values.to_dict() == {1: 0.0}
    (out,) = layers.run(layers.get("possession"), _ctx(15, overall_pressure_start_id=np.nan))
    assert np.isnan(out.values[1])


def test_the_table_lists_the_options_and_the_epv_asked_for():
    """The band is the ring and its key, so the table lists what they do not: the options and the
    EPV, under a heading that says it is EPV."""
    (out,) = layers.run(layers.get("possession"), _ctx(15))
    assert dict(out.table) == {"Options": ".0f", "Carry": "+.1%", "Pass": "+.1%"}
    assert out.heading == possession.HEADING
    assert out.cells.loc[1, ["Options", "Carry", "Pass"]].tolist() == [3.0, 0.004, 0.011]
    (out,) = layers.run(layers.get("possession", epv=("pass_epv_total",), options=None),
                        _ctx(15))
    assert list(out.table) == ["Pass"]
    for wrong in ({"pressure": "pressure"}, {"epv": ("epv",)}, {"options": "n_options"}):
        with pytest.raises(ValueError):
            layers.get("possession", **wrong)


def test_between_possessions_and_on_a_moved_frame_nothing_is_drawn():
    lay = layers.get("possession")
    (out,) = layers.run(lay, _ctx(25))
    assert out.values.empty and lay.title(_ctx(25)) == "No player on the ball at this moment"
    assert layers.run(lay, _ctx(15, moved=frozenset({1}))) == ()


@requires_data
def test_the_carrier_s_odds_are_read_off_his_possession_s_engagements_and_fit_beside_the_pitch():
    """On 1996435, a possession some defender engaged: xLoss and xShot are the start's values the
    provider writes on its engagements; with the EPV left out the table fits the column beside the
    pitch, which canvas.figure lays out without raising."""
    import matplotlib.pyplot as plt

    from trackviz.scene import Scene
    from trackviz.viz import canvas
    scene = Scene.load(1996435)
    ev = scene.events
    b = ev[ev["event_type"] == "on_ball_engagement"]
    pp = ev[ev["event_id"].isin(b["associated_player_possession_event_id"])
            & (ev["frame_end"] - ev["frame_start"] > 5)].iloc[0]
    first = b[b["associated_player_possession_event_id"] == pp["event_id"]].iloc[0]
    t = int(pp["frame_start"]) + 2
    lay = layers.get("possession", epv=(), odds=True)
    (out,) = layers.run(lay, scene.at(t))
    pid = int(pp["player_id"])
    assert list(out.table) == ["Options", "xLoss", "xShot"]
    assert out.cells.loc[pid, "xLoss"] == first["xloss_player_possession_start"]
    assert out.cells.loc[pid, "xShot"] == first["xshot_player_possession_start"]
    plt.close(canvas.figure(scene, t, [lay], legend="side").fig)


@requires_data
def test_on_a_real_frame_the_ring_is_on_the_carrier_and_every_value_is_his_row():
    """On 1996435, a possession that carries both pressure bands and its pass's EPV, read three
    frames into it and on its last frame: the ring is on its player, whose un-mirrored start sits
    on him in the tracking at its first frame, the start's band and then the end's, and the
    options and the two EPV changes are that possession's own row of the events."""
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ev = scene.events
    rows = ev[(ev["event_type"] == "player_possession") & ev["overall_pressure_end_id"].notna()
              & ev["pass_epv_total"].notna() & (ev["frame_end"] - ev["frame_start"] > 10)
              & (ev["overall_pressure_start_id"] != ev["overall_pressure_end_id"])]
    pp = rows.iloc[len(rows) // 2]
    pid = int(pp["player_id"])
    first = scene.at(int(pp["frame_start"])).players.set_index("player_id")
    assert np.hypot(*(first.loc[pid, ["x", "y"]].to_numpy(float)
                      - pp[["x_start", "y_start"]].to_numpy(float))) < 0.5
    for frame, when in ((int(pp["frame_start"]) + 3, "start"), (int(pp["frame_end"]), "end")):
        ctx = scene.at(frame)
        (out,) = layers.run(layers.get("possession"), ctx)
        assert possession.held(ctx)["event_id"] == pp["event_id"]
        assert out.values.to_dict() == {pid: (pp[f"overall_pressure_{when}_id"] - 1) / 4}
        assert out.cells.loc[pid, "Options"] == pp["n_passing_options"]
        assert out.cells.loc[pid, "Carry"] == pp["possession_epv_total"]
        assert out.cells.loc[pid, "Pass"] == pp["pass_epv_total"]
