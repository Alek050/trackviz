"""Count every unit of analysis in the SkillCorner open data and write sample_sizes.md.

Run, with the package installed: python docs/data_specs/audit_samples.py --jobs 20
One worker per match, each holding that match in memory. sample_sizes.md is overwritten on every
run, in this folder or the one --out names, and never edited by hand. Page numbers cite
SkillCorner's Dynamic Events CSV specification of 2025-02-16.

Definitions used throughout:
    in play    a frame with a period inside a phase of play, frame_start <= frame <= frame_end
    tracked    a frame carrying players, which is all 22 and the ball, or it carries nothing
    block      the out-of-possession phase type of that phase
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from trackviz import events, offside, recompute
from trackviz.config import data_dir
from trackviz.io import skillcorner as sc
from trackviz.phases import frame_lookup

OUT = pathlib.Path(__file__).resolve().parent
VALUES = ["xthreat", "xpass_completion", "passing_option_score"]
MATCHED = ["is_player_possession_start_matched", "is_player_possession_end_matched",
           "is_previous_pass_matched", "is_pass_reception_matched"]
RECOMPUTED = {  # attribute: (event types, the specification's definition, page)
    "inside_defensive_shape_start": ("PP", "inside the convex hull of all the opponents", 63),
    "n_opponents_ahead_start": ("PP", "opponents ahead along x, goalkeeper excluded", 84),
    "n_teammates_ahead_start": ("PP", "teammates ahead along x", 64),
    "location_to_player_in_possession_start": ("PO, OBR", "ahead, same line or behind, at 3 m", 25),
    "distance_to_player_in_possession_start": ("PO, OBR", "distance to the player in possession",
                                               50),
    "separation_start": ("PP, PO, OBR", "distance to the closest opponent", 64),
    "interplayer_distance_start": ("OBE", "distance to the player targeted", 61),
    "goal_side_start": ("OBE", "closer than the player targeted to the centre of its own goal", 62),
    "n_player_targeted_opponents_within_5m_start": ("OBE", "the target's opponents within 5 m", 64),
    "last_defensive_line_x_start": ("PP", "x of the last defender, the deepest outfield opponent",
                                    63),
}
DISTANCES = {"distance_to_player_in_possession_start", "separation_start",
             "interplayer_distance_start", "last_defensive_line_x_start"}
EVENT_COLS = ["event_type", "match_id", "team_id", "team_out_of_possession_phase_type", *VALUES,
              "targeted", "associated_off_ball_run_event_id",
              "associated_player_possession_event_id", "n_simultaneous_passing_options",
              "last_defensive_line_height_start", "organised_defense", "end_type", "start_type",
              "pass_outcome", *MATCHED, "player_id", "frame_end", "x_end", "y_end",
              "attacking_side", "last_defensive_line_x_end", "period", "frame_start", "x_start",
              "y_start", "player_in_possession_id", "player_targeted_id", *RECOMPUTED]
KIND = {"player_possession": "PP", "passing_option": "PO", "on_ball_engagement": "OBE",
        "off_ball_run": "OBR"}


def _flag(s: pd.Series) -> pd.Series:
    """A typed boolean with its blanks read as False."""
    return s.fillna(False).astype(bool)


def _keepers(match: sc.Match) -> set[int]:
    """The goalkeepers' ids, by their position on the sheet."""
    return set(match.roster.player_id[match.roster.position == "GK"])


def _placed(pp: pd.DataFrame, players: pd.DataFrame, match: sc.Match) -> dict:
    """Each possession's end, as the events give it and un-mirrored, against the tracking at its
    frame_end, and the provider's last-line x against the last defender there."""
    pp = pp.dropna(subset=["frame_end", "x_end", "y_end"])
    at = players.set_index(["frame_id", "player_id"])[["x", "y"]].reindex(
        pd.MultiIndex.from_arrays([pp.frame_end.astype(int), pp.player_id.astype(int)])).to_numpy()
    raw = np.hypot(*(at - pp[["x_end", "y_end"]].to_numpy()).T)
    unmirrored = np.hypot(*(at - events.unmirror(pp)[["x_end", "y_end"]].to_numpy()).T)
    at_frame = dict(tuple(players[players.frame_id.isin(pp.frame_end)].groupby("frame_id")))
    side = np.where(pp.team_id.eq(match.team_ids["home"]), "home", "away")
    keepers = _keepers(match)
    line = [recompute.last_defensive_line_x(
                recompute.Scene.of(at_frame[f], team, direction, keepers)) - de_line
            for f, team, direction, de_line in zip(pp.frame_end.astype(int), side,
                                                   pp.attacking_side, pp.last_defensive_line_x_end)
            if f in at_frame and pd.notna(de_line)]
    return {"raw": raw[~np.isnan(raw)], "unmirrored": unmirrored[~np.isnan(unmirrored)],
            "line": np.asarray(line)}


def _offside(frames: pd.DataFrame, players: pd.DataFrame, match: sc.Match) -> tuple[int, int, int]:
    """Tracked frames with a team in possession by the tracking's own column, those with at least
    one of its players in an offside position, and how many such players in all."""
    per_frame = offside.positions(frames, players, match).groupby("frame_id").offside.sum()
    return len(per_frame), int((per_frame > 0).sum()), int(per_frame.sum())


def _layer_reading(frames: pd.DataFrame, players: pd.DataFrame, pp: pd.DataFrame,
                   lookup: np.ndarray, match: sc.Match) -> tuple[np.ndarray, np.ndarray]:
    """The tracked frames the offside layer judges and, on each, how many attackers are in an
    offside position by the tracked point.

    The layer judges, in play, the team of the touch the frame follows (`offside.moments` on
    `offside.touches`), the player who played the ball aside. It reads the frame as it stands, and
    from a pass, a shot or a free kick to the next touch as the play found it, the frame that play
    was on (`offside.reading`), which is how the viewer reads it (`viewer.data.offside_layer`).
    """
    n_frames = int(frames.frame_id.max()) + 1
    in_play = np.zeros(n_frames, bool)
    in_play[:min(n_frames, len(lookup))] = lookup[:n_frames] >= 0
    touches = offside.touches(pp, in_play, frames, players, match)
    at, read, _ = offside.reading(touches, n_frames)
    judged = np.flatnonzero(at >= 0)
    ball_x = frames.set_index("frame_id").ball_x.reindex(read[judged]).to_numpy()
    keys = pd.DataFrame({
        "frame_id": read[judged], "ball_x": ball_x,
        "ball_poss_team_id": pd.array(touches.team_id.to_numpy()[at[judged]], dtype="Int64"),
        "ball_poss_player_id": pd.array(touches.player_id.to_numpy()[at[judged]], dtype="Int64"),
    }).drop_duplicates("frame_id")
    count = offside.positions(keys, players, match).groupby("frame_id").offside.sum()
    seen = count.reindex(read[judged]).to_numpy()
    ok = np.isin(judged, players.frame_id.unique()) & ~np.isnan(seen)
    return judged[ok], seen[ok].astype(int)


def _layer_offside(frames: pd.DataFrame, players: pd.DataFrame, pp: pd.DataFrame,
                   lookup: np.ndarray, match: sc.Match) -> tuple[int, int, int]:
    """Tracked frames the offside layer judges, those with at least one attacker in an offside
    position, and how many such players in all."""
    judged, count = _layer_reading(frames, players, pp, lookup, match)
    return len(judged), int((count > 0).sum()), int(count.sum())


def _recomputed(ev: pd.DataFrame, players: pd.DataFrame, match: sc.Match) -> dict:
    """The provider's geometric attributes, recomputed by `trackviz.recompute` at each event's
    start in its own team's attacking frame.

    Returns, per attribute, the agreement of each event (a bool, or the absolute difference for a
    distance), the distance from each event's start to its player in the tracking, and whether every
    `attacking_side` is its own team's, which for an on-ball engagement is the engaging team.
    """
    roster = match.roster.set_index("player_id")
    keepers = _keepers(match)
    home = match.team_ids["home"]
    flip = {"left_to_right": "right_to_left", "right_to_left": "left_to_right"}
    side = dict(enumerate(match.play_direction, start=1))
    own = [side[p] if t == home else flip[side[p]] for t, p in zip(ev.team_id, ev.period)]
    at = dict(tuple(players[players.frame_id.isin(ev.frame_start)].groupby("frame_id")))
    got = {k: [] for k in RECOMPUTED} | {"start": []}

    def put(key: str, provider, mine) -> None:
        if pd.isna(provider):
            return
        if key in DISTANCES:
            got[key].append(abs(mine - provider))
        elif isinstance(mine, (bool, str)):
            got[key].append(str(mine).lower() == str(provider).lower())
        else:
            got[key].append(float(mine) == float(provider))

    for r in ev.itertuples(index=False):
        pos = at.get(r.frame_start)
        if pos is None or r.player_id not in pos.player_id.to_numpy():
            continue
        scene = recompute.Scene.of(pos, roster.team[r.player_id], r.attacking_side, keepers)
        me = scene.at(r.player_id)
        got["start"].append((KIND[r.event_type], np.hypot(me[0] - r.x_start, me[1] - r.y_start)))
        for key, mine in recompute.event_attributes(r, scene, match.pitch_length).items():
            put(key, getattr(r, key), mine)
    got["own_side"] = (int(np.sum(np.asarray(own) == ev.attacking_side.to_numpy())), len(ev))
    return got


def audit_match(mid: int, root: sc.Root) -> dict:
    """Tracking, phase and event counts for one match. Frames per block are tracked in-play."""
    match = sc.read_match(mid, root)
    sheet = match.sheet
    phases = sc.read_phases(mid, root=root).dropna(subset=["frame_start", "frame_end"])
    phases = phases.astype({"frame_start": int, "frame_end": int}).reset_index(drop=True)
    lookup, shared = frame_lookup(phases)
    block = phases.team_out_of_possession_phase_type.to_numpy()

    frames, players = sc.read_tracking(mid, root, match)
    fr = frames.frame_id.to_numpy()
    phase = np.full(len(fr), -1)
    inside = fr < len(lookup)
    phase[inside] = lookup[fr[inside]]
    in_play, tracked = phase >= 0, np.isin(fr, players.frame_id.unique())

    ev = sc.read_events(mid, columns=EVENT_COLS, root=root)
    pp = ev[ev.event_type == "player_possession"]
    matched = {c: pp[c].astype("string").str.lower().map({"true": "True", "false": "False"})
                     .fillna("NaN").value_counts().to_dict() for c in MATCHED}
    events_csv = sc.match_file(mid, "dynamic_events.csv", root)
    return {
        "match_id": mid, "teams": (sheet["home_team"]["id"], sheet["away_team"]["id"]),
        "shared": shared, "in_play": int(in_play.sum()), "full": int((in_play & tracked).sum()),
        "frames": pd.Series(block[phase[in_play & tracked]]).value_counts().astype(int).to_dict(),
        "phases": phases.team_out_of_possession_phase_type.value_counts().astype(int).to_dict(),
        "events": ev.event_type.value_counts().astype(int).to_dict(),
        "end_types": pp.end_type.fillna("none").value_counts().astype(int).to_dict(),
        "matched": matched, "shots": int((pp.end_type == "shot").sum()),
        "passes": int((pp.end_type == "pass").sum()),
        # offside is labelled only as a pass outcome (p. 42)
        "offside": int((pp.pass_outcome == "offside").sum()),
        "placed": _placed(pp, players, match),
        "recomputed": _recomputed(ev, players, match),
        "offside_position": _offside(frames, players, match),
        "layer_offside": _layer_offside(frames, players, pp, lookup, match),
        "options": ev[ev.event_type == "passing_option"].drop(
            columns=["event_type", "end_type", "start_type", "pass_outcome", *MATCHED]),
        "header": tuple(pd.read_csv(events_csv, nrows=0).columns),
        "players": [(p["id"], p["playing_time"]["total"]["minutes_played"])
                    for p in sheet["players"] if (p.get("playing_time") or {}).get("total")],
    }


def _pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def _schema_line(rows: list[dict]) -> str:
    """One sentence on whether every match ships the same dynamic-events columns."""
    if len({frozenset(r["header"]) for r in rows}) == 1:
        return f"All {len(rows)} matches ship the same {len(rows[0]['header'])} columns."
    union = set().union(*(r["header"] for r in rows))
    gaps = {r["match_id"]: sorted(union - set(r["header"])) for r in rows
            if len(r["header"]) < len(union)}
    return ("The schema differs across matches: " + "; ".join(
        f"{m} lacks {', '.join(f'`{c}`' for c in cols)}" for m, cols in gaps.items()) + ".")


def _units(rows: list[dict]) -> list[str]:
    def total(key: str) -> int:
        return sum(r[key] for r in rows)

    event_counts = pd.DataFrame([r["events"] for r in rows]).sum()
    teams = pd.Series([t for r in rows for t in r["teams"]]).value_counts()
    lines = ["## By unit of analysis", "", "| unit | n |", "|---|---|",
             f"| matches | {len(rows)} |",
             f"| teams | {len(teams)} ({teams.min()} to {teams.max()} matches each) |",
             f"| in-play frames | {total('in_play'):,} |",
             f"| in-play frames that are tracked | {total('full'):,} "
             f"({_pct(total('full'), total('in_play'))}) |",
             f"| frames covered by two phases at once | {total('shared'):,} |",
             f"| phases of play | {sum(sum(r['phases'].values()) for r in rows):,} |"]
    for k in ["player_possession", "passing_option", "on_ball_engagement", "off_ball_run"]:
        lines.append(f"| `{k}` events | {int(event_counts.get(k, 0)):,} |")
    lines += [f"| passes (possessions ending in a pass) | {total('passes'):,} |",
              f"| shots (possessions ending in a shot) | {total('shots'):,} |",
              f"| offside passes (`pass_outcome == offside`) | {total('offside'):,} |", ""]

    blk = pd.DataFrame({k: pd.DataFrame([r[k] for r in rows]).sum() for k in ["phases", "frames"]})
    blk = blk.fillna(0).sort_values("frames", ascending=False)
    lines += ["## Out-of-possession phases", "", "Frames are tracked in-play frames.", "",
              "| phase | phases | frames |", "|---|---|---|"]
    lines += [f"| `{k}` | {int(r.phases):,} | {int(r.frames):,} |" for k, r in blk.iterrows()]
    return lines


def _people(rows: list[dict], root: sc.Root) -> list[str]:
    pl = pd.DataFrame([(r["match_id"], pid, m) for r in rows for pid, m in r["players"]],
                      columns=["match_id", "player_id", "minutes"]).query("minutes > 0")
    g = pl.groupby("player_id").agg(matches=("match_id", "nunique"), minutes=("minutes", "sum"))
    lines = ["", "## Per player", "",
             "From `playing_time.total.minutes_played` in `match.json`.", "",
             "| | |", "|---|---|",
             f"| players appearing | {len(g)} |",
             f"| matches per player | median {g.matches.median():.0f}, "
             f"mean {g.matches.mean():.1f}, max {g.matches.max()} |",
             f"| players in exactly one match | {(g.matches == 1).sum()} |",
             f"| minutes per player | median {g.minutes.median():.0f} |",
             f"| players over 180 minutes | {(g.minutes > 180).sum()} |",
             f"| players over 270 minutes | {(g.minutes > 270).sum()} |", "",
             "## Season aggregates", "",
             "Season-level, filtered to performances above 60 minutes, one row per player, "
             "team and",
             "position group. They describe a player's season, never a match.", "",
             "| file | rows | players | player-team pairs | player, team and position group |",
             "|---|---|---|---|---|"]
    for kind in ["obr", "passing", "physical"]:
        csv = data_dir(root) / "aggregates" / f"aus1league_{kind}aggregates_20242025.csv"
        a = pd.read_csv(csv, low_memory=False)
        pairs = a[["player_id", "team_id"]].drop_duplicates()
        grain = a[["player_id", "team_id", "position_group"]].drop_duplicates()
        lines.append(f"| `{kind}` | {len(a)} | {a.player_id.nunique()} | {len(pairs)} "
                     f"| {len(grain)} |")
        if kind == "physical":
            covered = g.index.isin(a.player_id).sum()
    lines += ["", f"Players appearing in the {len(rows)} matches with a physical row: "
              f"{covered} of {len(g)} ({_pct(covered, len(g))})."]
    return lines


def _options(rows: list[dict]) -> list[str]:
    po = pd.concat([r["options"] for r in rows], ignore_index=True)
    for c in ["targeted", "organised_defense"]:
        po[c] = _flag(po[c])
    po["has_run"] = po.associated_off_ball_run_event_id.notna()
    fill = po.groupby("match_id")[VALUES].agg(lambda s: s.notna().mean())
    by_match = po.groupby("match_id").associated_player_possession_event_id
    targeted = po[po.targeted].groupby("match_id").associated_player_possession_event_id
    lines = ["", "## Passing-option layer", "",
             "`xthreat`, `xpass_completion` and `passing_option_score` are SkillCorner model "
             "outputs,",
             "defined on p. 68 of the specification.", "",
             "| | |", "|---|---|",
             f"| passing options | {len(po):,} |",
             *[f"| `{c}` filled, worst match | {100 * fill[c].min():.2f}% |" for c in VALUES],
             f"| options targeted by the pass | {_pct(po.targeted.sum(), len(po))} |",
             f"| simultaneous options, median | "
             f"{po.n_simultaneous_passing_options.median():.0f} |",
             f"| options with a linked off-ball run | {_pct(po.has_run.sum(), len(po))} |",
             f"| player possessions carrying options | {by_match.nunique().sum():,} |",
             f"| of them with a targeted option | {targeted.nunique().sum():,} |",
             "", _schema_line(rows), "",
             "### By out-of-possession phase", "",
             "| phase | options | targeted | mean xThreat | mean xPass | mean score | with run "
             "| mean defensive line height | organised defence |",
             "|---|---|---|---|---|---|---|---|---|"]
    agg = po.groupby("team_out_of_possession_phase_type").agg(
        n=("xthreat", "size"), t=("targeted", "sum"), xt=("xthreat", "mean"),
        xp=("xpass_completion", "mean"), score=("passing_option_score", "mean"),
        run=("has_run", "mean"), line=("last_defensive_line_height_start", "mean"),
        org=("organised_defense", "mean"))
    for k, r in agg.sort_values("n", ascending=False).iterrows():
        lines.append(f"| `{k}` | {int(r.n):,} | {int(r.t):,} | {r.xt:.4f} | {r.xp:.3f} "
                     f"| {r.score:.3f} | {100 * r.run:.1f}% | {r.line:.2f} "
                     f"| {100 * r.org:.1f}% |")

    d = po[VALUES].dropna()
    X = np.column_stack([np.ones(len(d)), d.xthreat, d.xpass_completion])
    resid = d.passing_option_score - X @ np.linalg.lstsq(X, d.passing_option_score, rcond=None)[0]
    corr = d.corr()
    lines += ["", "### How the three option values relate", "",
              f"OLS of `passing_option_score` on `xthreat` and `xpass_completion`, "
              f"{len(d):,} options: "
              f"R² = {1 - resid.var() / d.passing_option_score.var():.4f}. "
              f"Correlations: score with "
              f"xThreat {corr.loc['passing_option_score', 'xthreat']:.4f}, score with xPass "
              f"{corr.loc['passing_option_score', 'xpass_completion']:.4f}, xThreat with xPass "
              f"{corr.loc['xthreat', 'xpass_completion']:.4f}."]
    return lines


def _matching(rows: list[dict]) -> list[str]:
    matched = {c: pd.DataFrame([r["matched"][c] for r in rows]).sum() for c in MATCHED}
    ends = pd.DataFrame([r["end_types"] for r in rows]).sum().sort_values(ascending=False)
    lines = ["", "## Wyscout matching, on player possessions", "",
             "Dynamic events are Wyscout events re-timed on the tracking; these flags say "
             "which parts",
             "matched.", "", "| flag | True | False | NaN |", "|---|---|---|---|"]
    for c, v in matched.items():
        lines.append(f"| `{c}` | {_pct(v.get('True', 0), v.sum())} "
                     f"| {_pct(v.get('False', 0), v.sum())} "
                     f"| {_pct(v.get('NaN', 0), v.sum())} |")
    lines += ["", "## Possession end types", "", "| `end_type` | possessions |", "|---|---|"]
    lines += [f"| `{k}` | {int(v):,} |" for k, v in ends.items()]
    return lines


def _q(a: np.ndarray, p: int) -> str:
    return f"{np.percentile(a, p):.2f} m"


def _on_tracking(rows: list[dict]) -> list[str]:
    raw, unm, line = (np.concatenate([r["placed"][k] for r in rows])
                      for k in ["raw", "unmirrored", "line"])
    own = np.sum([r["recomputed"]["own_side"] for r in rows], axis=0)
    start = pd.DataFrame([s for r in rows for s in r["recomputed"]["start"]],
                         columns=["kind", "gap"])
    lines = ["", "## Events on the tracking", "",
             "Every event is mirrored for its own team to attack +x (p. 11): `attacking_side` "
             "is the",
             f"direction the row's own team attacks in that period in {own[0]:,} of "
             f"{own[1]:,} rows,",
             "which for an on-ball engagement is the engaging team. Un-mirroring changes the "
             "sign of",
             "both coordinates.", "",
             "Where each event starts (`x_start`, `y_start`), un-mirrored, against its player "
             "in the",
             "tracking at its `frame_start`:", "",
             "| event | events | median | 90th pct | within 0.5 m |", "|---|---|---|---|---|"]
    for kind in ["PP", "PO", "OBE", "OBR"]:
        g = start.gap[start.kind == kind].dropna().to_numpy()
        lines.append(f"| {kind} | {len(g):,} | {_q(g, 50)} | {_q(g, 90)} "
                     f"| {_pct((g <= 0.5).sum(), len(g))} |")
    return lines + [
        "", "Where each player possession ends (`x_end`, `y_end`), against the possessing player",
        "in the tracking at its `frame_end`:",
        "", "| distance | median | 90th pct | 99th pct | within 0.5 m |",
        "|---|---|---|---|---|",
        f"| un-mirrored | {_q(unm, 50)} | {_q(unm, 90)} | {_q(unm, 99)} "
        f"| {_pct((unm <= 0.5).sum(), len(unm))} |",
        f"| taken as they come | {_q(raw, 50)} | {_q(raw, 90)} | {_q(raw, 99)} "
        f"| {_pct((raw <= 0.5).sum(), len(raw))} |", "",
        f"Over {len(unm):,} possessions.", "",
        "The provider's `last_defensive_line_x_end` against the last defender, the deepest",
        f"outfield opponent in the tracking at the same frame, over {len(line):,} possessions:",
        f"absolute difference median {_q(np.abs(line), 50)}, 90th percentile "
        f"{_q(np.abs(line), 90)}."]


def _recomputed_section(rows: list[dict]) -> list[str]:
    lines = ["", "## Provider attributes recomputed from the tracking", "",
             "Each attribute recomputed from the tracking at its event's `frame_start`, in the "
             "row's",
             "own frame, with the definition the specification writes down. Agreement is the "
             "share",
             "of events where the recomputed value equals the provider's or, for a distance, lies",
             "within 0.5 m of it.", "",
             "| attribute | events | definition | page | compared | agreement | median gap |",
             "|---|---|---|---|---|---|---|"]
    for key, (kinds, definition, page) in RECOMPUTED.items():
        v = np.asarray([x for r in rows for x in r["recomputed"][key]], dtype=float)
        if key in DISTANCES:
            agree, gap = (v <= 0.5).sum(), _q(v, 50)
        else:
            agree, gap = v.sum(), "—"
        lines.append(f"| `{key}` | {kinds} | {definition} | {page} | {len(v):,} "
                     f"| {_pct(agree, len(v))} | {gap} |")
    return lines


def _offside_section(rows: list[dict]) -> list[str]:
    own, layer = (np.sum([r[k] for r in rows], axis=0)
                  for k in ("offside_position", "layer_offside"))
    lines = ["", "## Offside positions in the tracking", "",
             "A player is in an offside position by the tracked point when, in the opponents'",
             "half, he is nearer their goal line than both the ball and the second-last",
             "opponent. It is a position, not an offence: a referee calls the offence (Law 11).",
             "Which team is judged, and on which frame, gives two counts of tracked frames:", "",
             "| reading | frames | with a player in an offside position "
             "| players when there is one |", "|---|---|---|---|"]
    readings = {"the tracking's possession": own, "the offside layer's": layer}
    for name, (n, one, total) in readings.items():
        lines.append(f"| {name} | {n:,} | {one:,} ({_pct(one, n)}) | {total / one:.2f} |")
    return lines + [
        "", "The tracking's possession judges, on the frame itself, the team the tracking names in",
        "possession of the ball, the player it puts on the ball aside. The layer judges, in play,",
        "the team of the touch the frame follows, the player who played the ball aside, and reads",
        "the frame as it stands or, from a pass, a shot or a free kick to the next touch, as the",
        "play found it. A touch is the start of a player possession, the pass, shot or clearance",
        "that ends one, or a free kick, all from the events; the ball going out of play ends the",
        "moment, and a header or a dribble touch that the events do not hold is not one."]


def render(rows: list[dict], root: sc.Root) -> str:
    rows = sorted(rows, key=lambda r: r["match_id"])
    head = ["# Sample sizes", "",
            "Written by `audit_samples.py`; do not edit by hand. Counts of what the open data",
            "holds.", "",
            "*In play* is a frame with a period inside a phase of play. *Tracked* means it carries",
            "players, which is all 22 and the ball, or it carries nothing. *Block* is the",
            "out-of-possession phase type of that phase.", ""]
    body = (_units(rows) + _people(rows, root) + _options(rows) + _matching(rows)
            + _on_tracking(rows) + _recomputed_section(rows) + _offside_section(rows))
    return "\n".join(head + body) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--root", help="open-data directory; by default TRACKVIZ_DATA, else the first "
                                   "data/ holding matches/ from here upwards or beside the package")
    ap.add_argument("--out", type=pathlib.Path, default=OUT,
                    help="the folder sample_sizes.md is written to; this one by default")
    args = ap.parse_args()
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=args.jobs)(delayed(audit_match)(m, args.root)
                                          for m in sc.match_ids(args.root))
    target = args.out / "sample_sizes.md"
    target.write_text(render(rows, args.root), encoding="utf-8")
    print(f"wrote {target.name}: {len(rows)} matches in {time.perf_counter() - t0:.1f} s "
          f"with {args.jobs} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
