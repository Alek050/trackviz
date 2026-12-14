"""presets.py: each of the provider's filters on 1996435 against a count made by hand from the
columns its article names, on the events as the provider delivers them (mirrored to attack +x),
and a frame's events kept to what a preset selects."""
import pandas as pd
import pytest

from conftest import requires_data
from trackviz import presets

HIGH = {"high_pressure", "very_high_pressure"}
HARD = {"hard", "very_hard"}
MID = {"center", "half_space_left", "half_space_right"}
MIDS = {"DM", "LDM", "RDM", "LM", "RM", "AM", "CM"}


def by_hand(r: pd.DataFrame) -> dict[str, int]:
    """Each preset's count, written out from the articles over the raw events, where a possession
    ending in a pass progresses from its end to the reception and a carry from start to end."""
    pp, op, en = (r[r.event_type == t] for t in ("player_possession", "passing_option",
                                                 "on_ball_engagement"))
    t = lambda s: s.fillna(False).astype(bool)  # noqa: E731
    recv = pp.start_type == "pass_reception"
    pressed = pp.overall_pressure_start.isin(HIGH)
    ahead = pd.concat([pp.x_end - pp.x_start, pp.player_targeted_x_reception - pp.x_end],
                      axis=1).max(axis=1)
    order = pp.sort_values(["frame_start", "event_id"])
    after = dict(zip(order.event_id, order.event_id.shift(-1)))
    owner = dict(zip(pp.event_id, pp.player_id))
    nxt = {e: after.get(p) for e, p, who in zip(
        op.event_id, op.associated_player_possession_event_id, op.player_id)
        if owner.get(after.get(p)) == who}
    line = (en.last_defensive_line_height_start > 30) & en.channel_start.isin(MID)
    low = en.team_out_of_possession_phase_type == "low_block"
    inside = (pp.pass_outcome.eq("successful") & t(pp.high_pass == False)  # noqa: E712
              & pp.furthest_line_break.isin(["first", "second_last"])
              & pp.furthest_line_break_type.eq("through")
              & pp.team_in_possession_phase_type.isin(["build_up", "create"]))
    mids = op.player_position.isin(MIDS)
    possession_inside = op.associated_player_possession_event_id.map(
        dict(zip(pp.event_id, pp.inside_defensive_shape_end)))
    outside = (mids & op.team_in_possession_phase_type.eq("create")
               & t(op.inside_defensive_shape_end == False)  # noqa: E712
               & t(possession_inside == False)  # noqa: E712
               & op.interplayer_direction.ne("forward") & op.interplayer_distance_range.ne("long"))
    diagonal = (mids & t(op.inside_defensive_shape_start == True)  # noqa: E712
                & op.interplayer_angle.abs().between(20, 60) & (op.n_opponents_bypassed >= 1))
    channel = (mids & op.associated_off_ball_run_subtype.isin(["behind", "cross_receiver"])
               & op.channel_start.isin(MID) & (op.speed_avg >= 20))
    got = t(op.received == True)  # noqa: E712
    nphase = dict(zip(pp.event_id, pp.current_team_in_possession_next_phase_type))
    third = {nxt[e] for e in op.event_id[diagonal & got] if e in nxt}
    high = en.team_out_of_possession_phase_type == "high_block"
    return {
        "drawing_pressure": (recv & pp.overall_pressure_start.isin(["no_pressure", "low_pressure"])
                             & (pp.duration >= 2) & pp.overall_pressure_end.isin(HIGH)).sum(),
        "escaped_pressure": (recv & pressed & pp.space_constraint_start.isin(HARD)
                             & pp.overall_pressure_end.isin(["medium_pressure", "low_pressure",
                                                             "no_pressure"])).sum(),
        "dangerous_under_pressure": (pressed & (pp.end_type.eq("shot") | (
            pp.end_type.eq("pass") & (pp.player_targeted_xthreat > 0.02)))).sum(),
        "progressive_under_pressure": (recv & pressed & (pp.end_type.eq("pass")
                                                         | t(pp.carry == True))  # noqa: E712
                                       & (ahead >= 8)).sum(),
        "tight_space_retained": (recv & pressed & pp.space_constraint_start.isin(HARD)
                                 & pp.passing_option_ease_start.isin(HARD)
                                 & ((pp.end_type.eq("pass") & pp.pass_outcome.eq("successful"))
                                    | pp.end_type.eq("foul_suffered"))).sum(),
        "stepping_forward": (line & en.trajectory_direction.eq("forward")).sum(),
        "covering_in_behind": (line & en.trajectory_direction.eq("backward")
                               & (en.distance_covered > 5)
                               & t(en.goal_side_start == True)).sum(),  # noqa: E712
        "protecting_the_box": (t(en.penalty_area_start == True)  # noqa: E712
                               & en.channel_start.isin(MID) & low).sum(),
        "protecting_the_goal": ((en.xshot_player_possession_max >= 0.5) & low).sum(),
        "inside_passes": inside.sum(),
        "inside_passes_pressed": (inside & pp.overall_pressure_end.isin(
            {"medium_pressure"} | HIGH)).sum(),
        "outside_the_block": outside.sum(),
        "diagonal_inside_the_block": diagonal.sum(),
        "channel_runs": channel.sum(),
        "outside_the_block_to_finish": sum(nphase.get(nxt.get(e)) == "finish"
                                           for e in op.event_id[outside]),
        "diagonal_received": (diagonal & got).sum(),
        "third_man": (pp.event_id.isin(third) & t(pp.one_touch.astype("boolean")
                                                  | pp.quick_pass.astype("boolean"))
                      & (pp.pass_angle.abs() > 70) & (pp.interplayer_distance >= 5)).sum(),
        "channel_run_received": (channel & got).sum(),
        "high_block_engagements": high.sum(),
        "hunting": (high & t(en.force_backward == True)).sum(),  # noqa: E712
        "stealing": (high & en.end_type.isin(presets.REGAIN)).sum(),
        "intense_pressing": (en.event_subtype.isin(["pressing", "pressure"])
                             & en.speed_avg_band.isin(["hsr", "sprinting"])).sum()}


@requires_data
def test_each_preset_counts_what_its_article_writes_out():
    """Every filter of the provider's articles is a preset with its words, article and credit, and
    on 1996435 selects as many events as the count written by hand from the raw events, at least
    one each."""
    from trackviz.io import skillcorner as sc
    from trackviz.scene import Scene
    got = presets.counts(Scene.load(1996435).events)
    want = pd.Series(by_hand(sc.read_events(1996435))).astype(int)
    assert set(got.index) == set(want.index) == set(presets.PRESETS)
    assert got.sort_index().to_dict() == want.sort_index().to_dict()
    assert (got > 0).all()
    for p in presets.PRESETS.values():
        assert p.words and p.article and p.path and p.credit().endswith("a filter by SkillCorner")


@requires_data
def test_a_frame_keeps_only_the_events_a_preset_selects():
    """At the passing moment of 1996435's most threatening diagonal option inside the block, the
    frame's options keep that one and drop those the preset does not select; the other event
    types are left as they were, and a name or the preset itself both work."""
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    p = presets.get("diagonal_inside_the_block")
    chosen = p.select(scene.events)
    e = scene.events.set_index("event_id").loc[chosen]
    frame = int(e.loc[e["xthreat"].idxmax(), "peak_passing_option_frame"])
    ctx = scene.at(frame)
    kept = presets.apply(ctx, "diagonal_inside_the_block").events
    options = ctx.events[ctx.events.event_type == "passing_option"]
    assert set(kept[kept.event_type == "passing_option"].event_id) == set(
        options.event_id[options.event_id.isin(chosen)])
    assert len(options) > (kept.event_type == "passing_option").sum() >= 1
    others = ctx.events.event_type != "passing_option"
    assert set(kept.event_id[kept.event_type != "passing_option"]) == set(
        ctx.events.event_id[others])
    assert presets.apply(ctx, p).events.equals(kept)
    with pytest.raises(KeyError, match="no preset"):
        presets.get("tiki_taka")


@requires_data
def test_a_received_option_leads_to_the_receiver_s_next_possession():
    """The receiver's possession is the one after the passer's, held by the option's player: on
    1996435 more than 90% of the received options have one, a floor set under the share measured
    there before it was written, and each is that player's."""
    from trackviz.io import skillcorner as sc
    ev = sc.read_events(1996435)
    link = presets.received(ev)
    got = ev[(ev.event_type == "passing_option") & (ev.received == True)]  # noqa: E712
    assert len(link) / len(got) > 0.9
    owner = ev.set_index("event_id").player_id
    assert (owner.reindex(link.to_numpy()).to_numpy()
            == owner.reindex(link.index).to_numpy()).all()
