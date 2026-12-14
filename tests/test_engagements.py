"""engagements.py: each engagement a lane from its defender to the carrier and its type by the
defender, his row of the table, his run into it, the pressing chain so far on where each of its
engagements began, the line-breaking option it took away struck through, and nothing on a moved
frame; on a real frame every piece on its player in the tracking, the chain placed with the
engaging team's side, since each event is mirrored for its own team."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import engagements, layers

pytestmark = requires_data


@pytest.fixture(scope="module")
def scene():
    from trackviz.scene import Scene
    return Scene.load(1996435)


def _chained(scene):
    """An engagement at least third in a pressing chain, run into from before it started, by a
    team attacking right to left in its period, so a sign error in the chain would show."""
    ev = scene.events
    b = ev[ev["event_type"] == "on_ball_engagement"]
    return b[(b["index_in_pressing_chain"] >= 3) & (b["frame_physical_start"] < b["frame_start"])
             & (b["attacking_side"] == "right_to_left")].iloc[0]


def test_each_engagement_is_a_lane_to_the_carrier_and_its_type_by_the_defender(scene):
    row = _chained(scene)
    t = int(row["frame_start"])
    lanes, words, trail, chain, *_ = layers.run(layers.get("engagements"), scene.at(t))
    pid, carrier = int(row["player_id"]), int(row["player_in_possession_id"])
    assert (pid, carrier) in set(zip(lanes.pairs["from_id"], lanes.pairs["to_id"]))
    assert lanes.style == "pressure" and words.values[pid] == engagements.WORDS[
        row["event_subtype"]]
    n, length = int(row["index_in_pressing_chain"]), int(row["pressing_chain_length"])
    assert words.cells.loc[pid, "Chain"].startswith(f"{n} of {length}")
    mine = trail.points[trail.points["player_id"] == pid]
    assert mine["frame_id"].min() == int(row["frame_physical_start"])
    assert mine["frame_id"].max() == t


def test_the_chain_so_far_sits_where_each_engagement_began_on_its_defender(scene):
    """Each point of the chain, in order, is its engagement's defender in the tracking at its first
    frame, within 0.5 m; left mirrored, the right-to-left ones would be tens of metres off. No
    word is set on the pitch, where it would cover the players."""
    row = _chained(scene)
    t = int(row["frame_start"])
    out = layers.run(layers.get("engagements"), scene.at(t))
    (chain,) = [o for o in out if o.heading == "Pressing chain"]
    points = [m for m in chain.marks if m.kind == "point"]
    (line,) = [m for m in chain.marks if m.kind == "line"]
    assert not [m for m in chain.marks if m.kind == "label"]
    ev = scene.events
    steps = ev[(ev["event_type"] == "on_ball_engagement")
               & (ev["pressing_chain_index"] == row["pressing_chain_index"])
               & (ev["frame_start"] <= t)].sort_values("frame_start", kind="stable")
    assert len(points) == len(steps) == len(line.xy) >= 3
    for m, step in zip(points, steps.itertuples()):
        at = scene.at(int(step.frame_start)).players.set_index("player_id")
        gap = np.hypot(*(at.loc[int(step.player_id), ["x", "y"]].to_numpy(float) - m.xy[0]))
        assert gap < 0.5
        if step.attacking_side == "right_to_left":
            assert np.hypot(*(at.loc[int(step.player_id), ["x", "y"]].to_numpy(float)
                              + m.xy[0])) > 5


def test_the_option_an_engagement_took_away_is_struck_through(scene):
    ev = scene.events
    b = ev[(ev["event_type"] == "on_ball_engagement")
           & ev["affected_line_breaking_passing_option_id"].notna()]
    for row in b.itertuples():
        t = int(row.frame_start)
        ctx = scene.at(t)
        option = ev.set_index("event_id").loc[row.affected_line_breaking_passing_option_id]
        if int(option["player_id"]) in set(ctx.players["player_id"]):
            break
    out = layers.run(layers.get("engagements"), ctx)
    (taken,) = [o for o in out if o.heading == "Option taken away"]
    at = ctx.players.set_index("player_id")[["x", "y"]]
    line = taken.marks[0].xy
    assert np.allclose(line[0], at.loc[int(row.player_in_possession_id)].to_numpy(float))
    assert np.allclose(line[1], at.loc[int(option["player_id"])].to_numpy(float))
    assert taken.style == "line_breaks" and len(taken.marks) == 2
    d, s = line[1] - line[0], np.diff(taken.marks[1].xy, axis=0)[0]
    assert np.hypot(*s) == pytest.approx(engagements.STRIKE_M)
    assert abs(d @ s) / (np.hypot(*d) * np.hypot(*s)) == pytest.approx(np.sqrt(0.5))


def test_the_keywords_keep_what_is_asked_and_a_moved_frame_offers_nothing(scene):
    row = _chained(scene)
    ctx = scene.at(int(row["frame_start"]))
    lanes, words = layers.run(layers.get("engagements", trails=False, chain=False, taken=False),
                              ctx)
    assert list(words.table) == ["Chain"]
    _, told = layers.run(layers.get("engagements", trails=False, chain=False, taken=False,
                                    outcome=True), ctx)
    assert list(told.table) == ["Chain", "Outcome"]
    pid = int(row["player_id"])
    others = set(engagements.WORDS) - {row["event_subtype"]}
    (lanes,) = layers.run(layers.get("engagements", subtypes=others), ctx)
    assert pid not in set(lanes.pairs["from_id"])
    moved = layers.Context(ctx.match, ctx.frame, ctx.players, ctx.events, frozenset({pid}),
                           scene)
    assert layers.run(layers.get("engagements"), moved) == ()
    with pytest.raises(ValueError, match="pressing"):
        layers.get("engagements", subtypes={"tackle"})


def test_the_default_table_fits_beside_the_pitch_on_the_longest_chain_cell(scene):
    """At 751 the chain's cell, "2 of 5, disruption", is as long as the longest of the twenty
    matches: alone the table fits the narrowest column, the 4:3 figure's, LEGEND_IN wide; with the
    Outcome column beside it the table outgrows that one and takes the 16:9 figure's, and with the
    size fixed at 4:3 it fails, the figure closed before the error reaches its caller."""
    import matplotlib.pyplot as plt

    from trackviz.viz import canvas
    (_, words, *_) = layers.run(layers.get("engagements"), scene.at(751))
    assert words.cells["Chain"].str.len().max() == 18
    plt.close(canvas.figure(scene, 751, [layers.get("engagements")], legend="side",
                            size="4:3").fig)
    wide = canvas.figure(scene, 751, [layers.get("engagements", outcome=True)], legend="side")
    assert tuple(wide.fig.get_size_inches()) == canvas.SIZES["16:9"]
    plt.close(wide.fig)
    open_before = plt.get_fignums()
    with pytest.raises(ValueError, match="list fewer columns"):
        canvas.figure(scene, 751, [layers.get("engagements", outcome=True)], legend="side",
                      size="4:3")
    assert plt.get_fignums() == open_before


def test_with_no_engagement_the_title_says_so(scene):
    ev = scene.events
    busy = set()
    for a, b in ev.loc[ev["event_type"] == "on_ball_engagement",
                       ["frame_start", "frame_end"]].to_numpy(int):
        busy.update(range(a, b + 1))
    quiet = next(int(f) for f in scene.frames.index if f not in busy and len(scene.at(f).players))
    lay = layers.get("engagements")
    (lanes,) = layers.run(lay, scene.at(quiet))
    assert lanes.pairs.empty and lay.title(scene.at(quiet)).startswith("No defender")
    assert isinstance(lanes.pairs, pd.DataFrame)
