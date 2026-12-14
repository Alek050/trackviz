"""runs.py: off-ball runs drawn from the tracking. A run under way is the part run so far and the
rest of it, both its runner's tracked path; a runner's next run, if it starts within `ahead_s`,
is a path from where he stands now to where it ends, a later one left out; each runner carries
the run's type in the provider's words, a coming one after "Next:"; the subtypes, runners and
seconds asked for are kept; nothing is offered on a moved frame; and on a real frame the words
are the events' own subtypes."""
import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import layers, runs
from trackviz.io import Match
from trackviz.passing_options import NOT_TARGETED

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame({"player_id": [1, 2], "jersey_number": [9, 7],
                            "position": ["CF", "LW"]}), {})


def _scene():
    """Frames 0 to 99 at 10 fps; 1 runs in behind from frame 0 to 9, 2 makes a support run from
    frame 30 to 39, 2.5 s after frame 5, and an overlap from frame 70, 6.5 s after it."""
    from trackviz.scene import Scene
    f = np.arange(100)
    players = pd.concat([pd.DataFrame({"frame_id": f, "period": 1, "player_id": pid,
                                       "team": "home", "x": x0 + 0.5 * f, "y": y0})
                         for pid, x0, y0 in ((1, 0.0, 0.0), (2, -10.0, 20.0))])
    frames = pd.DataFrame({"frame_id": f, "period": 1, "clock_s": f / 10, "ball_x": 0.0,
                           "ball_y": 0.0}).set_index("frame_id", drop=False)
    events = pd.DataFrame({"event_type": "off_ball_run", "player_id": [1, 2, 2],
                           "event_subtype": ["behind", "support", "overlap"],
                           "frame_start": [0, 30, 70], "frame_end": [9, 39, 79]})
    return Scene(MATCH, frames, players.sort_values("frame_id", kind="stable"), events,
                 pd.DataFrame())


def test_a_run_under_way_is_its_path_so_far_and_the_rest_and_a_coming_one_its_path_ahead():
    so_far, rest, coming, words = layers.run(layers.get("runs"), _scene().at(5))
    assert list(so_far.points["frame_id"]) == list(range(6))
    assert list(rest.points["frame_id"]) == list(range(5, 10))
    assert set(so_far.points["player_id"]) == {1} and set(rest.points["player_id"]) == {1}
    assert list(coming.points["frame_id"]) == list(range(5, 40))
    assert set(coming.points["player_id"]) == {2}
    np.testing.assert_allclose(so_far.points["x"], 0.5 * np.arange(6))
    assert words.values.to_dict() == {1: "Run in behind", 2: "Next: Support"}
    assert all(o.style == "runs" and o.provenance == "provider model"
               for o in (so_far, rest, coming, words))
    assert so_far.bold and rest.bold and coming.bold
    assert [o.heading for o in (so_far, rest, coming)] == [
        "Run so far", "Rest of the run", "Next run, within 5 s"]


def test_the_subtypes_runners_and_seconds_asked_for_are_kept():
    ctx = _scene().at(5)
    (so_far, rest, words) = layers.run(layers.get("runs", ahead_s=0), ctx)
    assert words.values.to_dict() == {1: "Run in behind"}
    (coming, words) = layers.run(layers.get("runs", subtypes={"support"}), ctx)
    assert words.values.to_dict() == {2: "Next: Support"}
    (coming, words) = layers.run(layers.get("runs", players={2}, ahead_s=7.0), ctx)
    assert words.values.to_dict() == {2: "Next: Support"}
    assert coming.points["frame_id"].max() == 39
    (coming, words) = layers.run(layers.get("runs", subtypes={"overlap"}, ahead_s=7.0), ctx)
    assert words.values.to_dict() == {2: "Next: Overlap"}
    assert layers.run(layers.get("runs", words=False), ctx)[-1].heading.startswith("Next run")
    with pytest.raises(ValueError, match="behind"):
        layers.get("runs", subtypes={"sprint"})


def test_a_moved_frame_offers_no_runs_and_a_quiet_one_says_so():
    scene = _scene()
    ctx = scene.at(5)
    moved = layers.Context(ctx.match, ctx.frame, ctx.players, ctx.events, frozenset({1}), scene)
    assert layers.run(layers.get("runs"), moved) == ()
    quiet = scene.at(90)
    lay = layers.get("runs")
    (empty,) = layers.run(lay, quiet)
    assert empty.points.empty and lay.title(quiet) == "No off-ball runs at this moment"


def _valued(peak=12.0):
    """`_scene` with the provider's values and links: the run in behind made option o1, whose
    passing moment is `peak`, three frames after the run ends; the support run made none."""
    from trackviz.scene import Scene
    s = _scene()
    runs_ = s.events.assign(event_id=["r1", "r2", "r3"], xthreat=[0.031, 0.004, 0.002],
                            xpass_completion=[0.62, 0.91, 0.8], dangerous=[True, False, False],
                            targeted=[True, False, False], received=[False, False, False])
    option = pd.DataFrame({"event_id": ["o1"], "event_type": "passing_option", "player_id": 1,
                           "frame_start": 0, "frame_end": 12, "peak_passing_option_frame": peak,
                           "associated_off_ball_run_event_id": "r1"})
    ev = pd.concat([runs_, option], ignore_index=True).assign(end_type=None)
    return Scene(s.match, s.frames, s.players, ev, pd.DataFrame())


def test_with_moment_a_run_is_full_on_its_passing_moment_faded_off_it_and_kept_until_it():
    """Run r1 ends at frame 9 and is valued at frame 12: with `moment` it is still drawn at 12, at
    full strength there and at MOMENT_FADE at 5; without, it is gone at 12. The support run, made
    no option, has no moment and is faded."""
    from trackviz.passing_options import MOMENT_FADE
    scene = _valued()
    lay = layers.get("runs", moment=True)
    so_far, rest, coming, _ = layers.run(lay, scene.at(5))
    assert set(so_far.points["strength"]) == {MOMENT_FADE}
    assert set(coming.points["strength"]) == {MOMENT_FADE}
    held, _, _ = layers.run(lay, scene.at(12))
    assert set(held.points["player_id"]) == {1} and set(held.points["strength"]) == {1.0}
    assert held.points["frame_id"].max() == 12
    plain = layers.run(layers.get("runs"), scene.at(12))
    assert 1 not in set(plain[0].points["player_id"]) and "strength" not in plain[0].points


def test_with_values_the_runner_s_table_lists_the_run_s_own_values():
    scene = _valued()
    *_, words = layers.run(layers.get("runs", values=True), scene.at(5))
    assert dict(words.table) == runs.TABLE
    assert words.cells.loc[1].tolist() == [0.031, 0.62, "Targeted"]
    assert words.cells.loc[2].tolist() == [0.004, 0.91, NOT_TARGETED]
    with pytest.raises(ValueError, match="words"):
        layers.get("runs", values=True, words=False)


@requires_data
def test_on_a_real_frame_a_run_is_full_on_its_passing_moment_with_the_provider_s_values():
    """On 1996435, a targeted run whose option's passing moment falls inside it, drawn at that
    moment, so its outcome is read off the data too: its
    runner's path is at full strength, every other at MOMENT_FADE, and its table row is the run's
    own row of the events. Each control changes one value of that row, xThreat, xPass, received
    or targeted, and the table follows it, so every value is read off the run, not off its option
    or a constant."""
    from dataclasses import replace

    from trackviz.passing_options import MOMENT_FADE
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ev = scene.events
    r = ev[ev["event_type"] == "off_ball_run"].assign(
        moment=lambda d: d["event_id"].map(scene.passing_moments))
    inside = r[(r["frame_start"] < r["moment"]) & (r["moment"] < r["frame_end"])
               & r["targeted"].astype("boolean").fillna(False)]
    run = inside.iloc[len(inside) // 2]
    t, pid = int(run["moment"]), int(run["player_id"])
    lay = layers.get("runs", moment=True, values=True)
    out = layers.run(lay, scene.at(t))
    so_far, words = out[0], out[-1]
    strength = so_far.points.groupby("player_id")["strength"].first()
    assert strength[pid] == 1.0 and (strength.drop(pid) == MOMENT_FADE).all()
    row = words.cells.loc[pid]
    assert row["xT"] == run["xthreat"] and row["xPass"] == run["xpass_completion"]
    assert row["Outcome"] == ("Received" if bool(run["received"]) else "Targeted")

    def row_with(**values) -> pd.Series:
        changed = ev.copy()
        for col, value in values.items():
            changed.loc[run.name, col] = value
        *_, w = layers.run(lay, replace(scene, events=changed).at(t))
        return w.cells.loc[pid]
    received = bool(run["received"])
    assert row_with(xthreat=run["xthreat"] + 0.5)["xT"] == pytest.approx(run["xthreat"] + 0.5)
    assert row_with(xpass_completion=0.01)["xPass"] == pytest.approx(0.01)
    assert row_with(received=not received)["Outcome"] == ("Targeted" if received else "Received")
    assert row_with(targeted=False, received=False)["Outcome"] == NOT_TARGETED


@requires_data
def test_a_runner_on_two_runs_at_once_reads_the_later_one():
    """Where one run of a runner hands over to the next, the two overlap for a few frames: on
    1874553 his word, his row of the table and his path at the end of the overlap are all the
    later run's, one point a frame."""
    from trackviz.scene import Scene
    scene = Scene.load(1874553)
    ev = scene.events
    r = ev[ev["event_type"] == "off_ball_run"].sort_values(["player_id", "frame_start"],
                                                           kind="stable")
    first = r[r.groupby("player_id")["frame_start"].shift(-1) <= r["frame_end"]].iloc[0]
    later = r.iloc[r.index.get_loc(first.name) + 1]
    t, pid = int(first["frame_end"]), int(first["player_id"])
    assert int(later["frame_start"]) < t
    so_far, *_, words = layers.run(layers.get("runs", values=True), scene.at(t))
    assert words.values[pid].startswith(runs.WORDS[later["event_subtype"]])
    row = words.cells.loc[pid]
    assert row["xT"] == later["xthreat"] and row["xPass"] == later["xpass_completion"]
    mine = so_far.points.loc[so_far.points["player_id"] == pid, "frame_id"]
    assert mine.is_unique and mine.min() == int(later["frame_start"]) and mine.max() == t


@requires_data
def test_on_a_real_frame_the_words_are_the_events_subtypes():
    """At 28168 two runs are under way and one starts within 5 s, read off the events."""
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28168)
    *paths, words = layers.run(layers.get("runs"), ctx)
    ev = scene.events
    r = ev[ev["event_type"] == "off_ball_run"]
    under_way = r[(r["frame_start"] <= 28168) & (28168 <= r["frame_end"])]
    clock = scene.frames["clock_s"]
    coming = r[(r["frame_start"] > 28168) & (r["frame_start"].map(clock) <= clock[28168] + 5)]
    assert len(under_way) == 2 and len(coming) == 1
    for pid, subtype in zip(under_way["player_id"], under_way["event_subtype"]):
        assert runs.WORDS[subtype] in words.values[int(pid)]
    for pid, subtype in zip(coming["player_id"], coming["event_subtype"]):
        assert f"Next: {runs.WORDS[subtype]}" in words.values[int(pid)]
