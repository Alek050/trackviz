"""Offside positions, and the moment Law 11 judges them: a position, never an offence.

Law 11 (IFAB Laws of the Game 2024/25, the edition in force on every match of the data) puts a
player in an offside position when any part of the head, body or feet is in the opponents' half, the
halfway line excluded, and nearer their goal line than both the ball and the second-last opponent;
the hands and arms of every player do not count, and level is onside. The line that decides is
therefore the furthest along the attack of three: the second-last opponent's deepest part, the
ball's leading part ("the ball's closest part to the goal", FIFA Quality Programme for Offside
Technology: Test Manual, scenario 5) and the halfway line. The tracking gives one point per player,
and without more `positions` reads that point; a caller that draws bodies passes, per row, the
extent along x of the parts that count, and the line and the positions are read off the body
instead. `extents` puts the extents of bodies drawn on the pose's clock onto the tracking's, as the
cache keeps them for the layer. The second-last opponent is found by rank within each frame, so a
frame after a sending-off reads the same way, and a defender off the pitch counts where the tracking
has him.

The position is judged at the first point of contact of a team-mate's play or touch, and a keeper's
throw at its release. It holds through a rebound off the frame, an official or an opponent and
through a save; an opponent's deliberate play ends it (11.2), and a ball received directly from a
goal kick, a throw-in or a corner kick brings no offence (11.3). `moments` turns a match's touches
into the moment each frame is judged at, and `judged` reads every frame as its moment found it, so
a run made after the pass never puts a player offside and one who drops back after it stays as the
pass found him; the player who played or touched the ball is not judged, Law 11 judging his
team-mates. Whether a position becomes an offence needs involvement in play and a referee, so the
layer, `Offside`, lights positions and never calls one.

`touches` takes those touches from the dynamic events, and `reading` is how the layer reads a
frame, as the 3D viewer does: live, on the frame itself, except from a pass, a shot or a free kick
to the next touch, when it holds as that play found it.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from .io import Match
from .layers import Context, Layer, Mark, Marks, Output, PerPlayer, register
from .pose import pose_frame

if TYPE_CHECKING:
    from .scene import Scene

BALL_RADIUS_M = 0.11         # Law 2: a size 5 ball is 68 to 70 cm round
LEVEL_M = 1e-4               # nearer is level: under the tracking's 1 cm, over float32's rounding
# The ball's events as the layer reads them: the possession ends that are a touch of their own, the
# starts that follow a free kick, and the plays whose reading holds to the next touch
TOUCH_ENDS = ("pass", "shot", "clearance")
FREE_KICKS = ("free_kick_reception", "free_kick_interception")
HOLDS = ("pass", "shot", "free_kick")
TOUCH_COLUMNS = ["frame", "team_id", "kind", "player_id", "play"]


def positions(frames: pd.DataFrame, players: pd.DataFrame, match: Match,
              ball_radius: float = BALL_RADIUS_M) -> pd.DataFrame:
    """The players rows of every frame with a team judged, with eight columns added.

    frames   frame_id, ball_x (the ball's centre, as tracked) and ball_poss_team_id, the team whose
             positions are judged: the team of whoever played or touched the ball at the moment
             (`moments`); frames without one are skipped. Optionally ball_poss_player_id, that
             player, who is not judged on his own play
    players  frame_id, period, player_id, team and x; optionally x_min and x_max, the extent along
             x of the parts of a body that count under Law 11, which the point x stands for
             without them

    attacking    the player's team is the one judged
    offside      an attacker in an offside position, past the line by more than LEVEL_M
    sets_line    the second-last opponent of the attackers
    line_x       the line that decides, in the tracking's frame, the same on every row of a frame
    line_by      what sets it: "defender", "ball" or "halfway"
    defender_x   the second-last opponent's own line, where his body's deepest part is
    front_x      the x of the player's point furthest along the attack, the one Law 11 compares
    attack_sign  +1 when the attack runs towards +x in the tracking's frame, -1 when towards -x
    """
    keep = [c for c in ("frame_id", "ball_x", "ball_poss_team_id", "ball_poss_player_id")
            if c in frames]
    p = players.merge(frames.loc[frames["ball_poss_team_id"].notna(), keep], on="frame_id")
    frame = p["frame_id"].to_numpy()
    home_on_ball = p["ball_poss_team_id"].to_numpy(dtype=np.int64) == match.team_ids["home"]
    attacking = p["team"].to_numpy() == np.where(home_on_ball, "home", "away")
    home_right = np.array([d == "left_to_right" for d in match.play_direction])
    # the attack runs the way the home team plays when it is judged, and the other way otherwise
    s = np.where(home_right[p["period"].to_numpy() - 1] == home_on_ball, 1.0, -1.0)
    x = p["x"].to_numpy(float)
    low = p["x_min"].to_numpy(float) if "x_min" in p else x
    high = p["x_max"].to_numpy(float) if "x_max" in p else x
    along = np.where(s > 0, high, -low)
    defenders_first = pd.Series(np.where(attacking, -np.inf, along)).groupby(frame)
    sets_line = ~attacking & (defenders_first.rank(method="first", ascending=False) == 2).to_numpy()
    defender = (pd.Series(np.where(sets_line, along, np.nan)).groupby(frame).transform("max")
                .to_numpy())
    ball = s * p["ball_x"].to_numpy(float) + ball_radius
    # NaN where the frame has no second-last opponent, and no one is then offside
    line = np.maximum(np.maximum(defender, ball), 0.0)
    line_by = np.select([line == defender, line == ball], ["defender", "ball"], "halfway")
    on_ball = (p["player_id"].eq(p["ball_poss_player_id"]).fillna(False).to_numpy(bool)
               if "ball_poss_player_id" in p else np.zeros(len(p), bool))
    return p[list(players.columns)].assign(
        attacking=attacking, offside=attacking & ~on_ball & (along > line + LEVEL_M),
        sets_line=sets_line,
        line_x=s * line, line_by=np.where(np.isnan(line), None, line_by), defender_x=s * defender,
        front_x=s * along, attack_sign=s)


def moments(touches: pd.DataFrame, n_frames: int) -> np.ndarray:
    """(n_frames,) the position in `touches` of the touch each frame is judged at, -1 where none.

    touches  one row per event of the ball, in any order, on the caller's clock of n_frames:
             frame, team_id, and kind, one of
               "touch"       a player plays or touches the ball: the moment for that player's
                             team, which ends the other team's, as an opponent's deliberate play
                             does (11.2); a free kick is a "touch" at the kick
               "deflection"  a touch that is not a play: a new moment if the judged team's own
                             player makes it, as a team-mate's accidental touch is one; by the
                             other team, a rebound, a deflection or a save that keeps the moment
                             (11.2); with no moment running, none
               "stop"        the ball goes out of play: no moment until the next touch, so a goal
                             kick, a throw-in or a corner kick is read from the first touch after
                             it (11.3)
    """
    order = np.argsort(touches["frame"].to_numpy(int), kind="stable")
    frame = touches["frame"].to_numpy(int)[order]
    team, kind = touches["team_id"].to_numpy()[order], touches["kind"].to_numpy()[order]
    out = np.full(n_frames, -1)
    current, current_team = -1, None
    for i, (f, who, k) in enumerate(zip(frame, team, kind)):
        if k == "stop":
            current, current_team = -1, None
        elif k == "touch" or (current >= 0 and who == current_team):
            current, current_team = int(order[i]), who
        end = frame[i + 1] if i + 1 < len(frame) else n_frames
        out[max(f, 0):max(end, 0)] = current
    return out


def judged(frames: pd.DataFrame, players: pd.DataFrame, match: Match, touches: pd.DataFrame,
           ball_radius: float = BALL_RADIUS_M) -> pd.DataFrame:
    """Every frame a moment covers, read as Law 11 reads it: `positions` on the frame of the touch
    it is judged at (`moments`), held until the next one.

    frames   frame_id and ball_x
    players  as `positions` takes them
    touches  as `moments` takes them, frame on the frames' frame_id; optionally player_id, who
             played or touched the ball and is not judged on his own play

    Returns `positions`'s rows as the players stood at the moment, frame_id the frame read and
    judged_at the moment's; frames no moment covers are left out.
    """
    at = moments(touches, int(frames["frame_id"].max()) + 1)
    read = np.intersect1d(np.flatnonzero(at >= 0), frames["frame_id"].to_numpy())
    link = pd.DataFrame({"frame_id": read, "judged_at": touches["frame"].to_numpy(int)[at[read]]})
    held = touches.iloc[np.unique(at[read])]
    moment = pd.DataFrame({"frame_id": held["frame"].to_numpy(int),
                           "ball_poss_team_id": pd.array(held["team_id"], dtype="Int64")})
    if "player_id" in touches:
        moment["ball_poss_player_id"] = pd.array(held["player_id"], dtype="Int64")
    moment = moment.merge(frames[["frame_id", "ball_x"]], on="frame_id")
    out = positions(moment, players, match, ball_radius).rename(columns={"frame_id": "judged_at"})
    return link.merge(out, on="judged_at")


def touches(possessions: pd.DataFrame, in_play: np.ndarray, frames: pd.DataFrame,
            players: pd.DataFrame, match: Match) -> pd.DataFrame:
    """The ball's events on the tracking's clock, as `moments` takes them, in order of frame.

    The start of each player possession is a touch of its team, its `play` "receive", and its end
    too when a pass, a shot or a clearance, its `play` that end type; a free kick is a touch at the
    kick (`_free_kicks`); the ball going out of play, where `in_play` turns False, is a stop. The
    events hold no header or dribble touch, so those are not here.

    possessions  the player possessions: frame_start, frame_end, player_id, team_id, end_type and
                 start_type
    in_play      (n_frames,) True on the frames a phase of play covers
    frames       frame_id, ball_x and ball_y; players: frame_id, player_id, team, x and y
    """
    pp = possessions.dropna(subset=["frame_start", "frame_end", "player_id"])
    plays = pp[pp["end_type"].isin(TOUCH_ENDS)]
    out = pd.concat([
        pd.DataFrame({"frame": pp["frame_start"].astype(int), "team_id": pp["team_id"],
                      "kind": "touch", "player_id": pp["player_id"].astype(int),
                      "play": "receive"}),
        pd.DataFrame({"frame": plays["frame_end"].astype(int), "team_id": plays["team_id"],
                      "kind": "touch", "player_id": plays["player_id"].astype(int),
                      "play": plays["end_type"]})])
    # a first-time pass receives and plays on one frame, and the play is the moment: it goes last
    out = out.assign(late=out["play"].ne("receive")).sort_values(
        ["frame", "late"], kind="stable").drop(columns="late")
    stops = pd.DataFrame({"frame": np.flatnonzero(~in_play & np.r_[True, in_play[:-1]]),
                          "team_id": -1, "kind": "stop", "player_id": -1, "play": "stop"})
    return pd.concat([out, stops, _free_kicks(pp, in_play, frames, players, match)],
                     ignore_index=True).sort_values("frame", kind="stable", ignore_index=True)


def _free_kicks(pp: pd.DataFrame, in_play: np.ndarray, frames: pd.DataFrame,
                players: pd.DataFrame, match: Match) -> pd.DataFrame:
    """A touch at each free kick, which the events do not hold: on the frame play last resumed
    before the possession the kick starts, by the kicking team's player nearest the ball. The
    kicking team is the possession's own after a `free_kick_reception` and the other after a
    `free_kick_interception`."""
    resumes = np.flatnonzero(in_play & ~np.r_[True, in_play[:-1]])
    at = dict(tuple(players[players["frame_id"].isin(resumes)].groupby("frame_id")))
    ball = frames.set_index("frame_id")[["ball_x", "ball_y"]]
    rows = []
    for r in pp[pp["start_type"].isin(FREE_KICKS)].itertuples():
        before = resumes[resumes <= r.frame_start]
        if not len(before) or before[-1] not in at:
            continue
        k, own = int(before[-1]), "home" if r.team_id == match.team_ids["home"] else "away"
        other = "away" if own == "home" else "home"
        side = own if r.start_type == "free_kick_reception" else other
        mine, (bx, by) = at[k][at[k]["team"] == side], ball.loc[k]
        if mine.empty or np.isnan(bx):
            continue
        near = np.argmin(np.hypot(mine["x"].to_numpy() - bx, mine["y"].to_numpy() - by))
        rows.append((k, match.team_ids[side], "touch", int(mine["player_id"].to_numpy()[near]),
                     "free_kick"))
    return pd.DataFrame(rows, columns=TOUCH_COLUMNS)


def reading(touches: pd.DataFrame, n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How the offside layer reads each of n_frames frames, from `touches`: three (n_frames,)
    arrays.

    at    the position in `touches` of the touch the frame is judged at (`moments`), -1 where none
    read  the frame whose positions are judged: the frame itself, except from a pass, a shot or a
          free kick (HOLDS) to the next touch or stop, where it is that play's frame
    held  "pass" or "shot" on the frames a play holds after its own, else None; a free kick, which
          a team-mate receives or an opponent intercepts, holds as the pass it is
    """
    at = moments(touches, n_frames)
    order = np.argsort(touches["frame"].to_numpy(int), kind="stable")
    frame, play = touches["frame"].to_numpy(int)[order], touches["play"].to_numpy()[order]
    read, held = np.arange(n_frames), np.full(n_frames, None, object)
    for i in np.flatnonzero(np.isin(play, HOLDS)):
        after = np.searchsorted(frame, frame[i], side="right")
        end = frame[after] if after < len(frame) else n_frames
        read[frame[i]:end] = frame[i]
        held[frame[i] + 1:end] = "shot" if play[i] == "shot" else "pass"
    return at, read, held


def extents(frames: np.ndarray, p0: int, extent: np.ndarray, estimated: np.ndarray,
            players: Sequence[int]) -> pd.DataFrame:
    """The body extents the layer reads, on each tracking frame of `frames`, from bodies drawn on
    the pose frames p0, p0 + 1, ...: `extent` (P, N, 2) the x of the hindmost and the foremost
    point of each body that Law 11 counts, `estimated` (P, N) where a body is not measured, and
    `players` the N player ids. A tracking frame between two pose frames reads the two linearly,
    as the 3D page draws the bodies between them, and is imputed where either of the two is; one
    outside them reads the nearest. Columns frame_id, player_id, x_min, x_max (float32, as the
    cache keeps positions) and imputed, a row per frame and player."""
    u = np.clip(pose_frame(frames) - p0, 0, len(extent) - 1)
    lo = np.floor(u).astype(int)
    hi, w = np.minimum(lo + 1, len(extent) - 1), u - np.floor(u)
    x = extent[lo] * (1 - w)[:, None, None] + extent[hi] * w[:, None, None]
    imputed = estimated[lo] | (estimated[hi] & (w > 0)[:, None])
    n = len(players)
    return pd.DataFrame({"frame_id": np.repeat(np.asarray(frames, np.int64), n),
                         "player_id": np.tile(np.asarray(players, np.int64), len(frames)),
                         "x_min": x[..., 0].ravel().astype(np.float32),
                         "x_max": x[..., 1].ravel().astype(np.float32),
                         "imputed": imputed.ravel()})


# ── the layer ───────────────────────────────────────────────────────────────────────────────────

TITLE = "Offside positions"
LABEL_RISE_M = 1.9           # set by eye: a held line's tag, its middle this far into the margin


class _Reading(NamedTuple):
    """A frame's reading: the frame whose positions are judged, "pass" or "shot" on a frame a play
    holds after its own, the touch it is judged at (a row of `touches`), and `positions`'s rows of
    that frame."""

    frame: int
    held: str | None
    touch: pd.Series
    rows: pd.DataFrame


def _on_bodies(players: pd.DataFrame, scene: Scene, f: int, moved: frozenset[int]
               ) -> pd.DataFrame:
    """`players` of frame `f` with x_min, x_max and imputed off the bodies the match has cached
    (`Scene.bodies_at`), the tracked point, measured, for a player with none; on a moved frame
    each moved player's body goes with him along x and is imputed, since no one measured it
    there. Unchanged in a match with no bodies."""
    at = scene.bodies_at(f)
    if at is None or at.empty:
        return players
    out = players.drop(columns=["x_min", "x_max", "imputed"], errors="ignore").merge(
        at[["player_id", "x_min", "x_max", "imputed"]], on="player_id", how="left")
    x, body = out["x"].to_numpy(float), out["x_min"].notna().to_numpy()
    lo, hi = (np.where(body, out[c].to_numpy(float), x) for c in ("x_min", "x_max"))
    imputed = out["imputed"].eq(True).to_numpy()
    if moved:
        real = scene.between(f, f).set_index("player_id")["x"]
        mine = out["player_id"].isin(moved).to_numpy() & body
        dx = x[mine] - real.reindex(out["player_id"][mine]).to_numpy(float)
        lo[mine], hi[mine], imputed[mine] = lo[mine] + dx, hi[mine] + dx, True
    return out.assign(x_min=lo, x_max=hi, imputed=imputed)


@register
class Offside(Layer):
    """Law 11's line and the attackers in an offside position at the frame, read as the 3D viewer
    reads them (`reading`): a position, never an offence.

    It draws the line that decides across the pitch, dashed when an imputed body sets it, and
    asked, "At the pass" or "At the shot" over a held one; rings the second-last defender when
    his body sets it; and rings in the colour of danger, red, each attacker in an offside
    position where he stands, with a line where his front was when the play was judged. The
    player on the ball is
    the one the tokens ring (`trackviz.viz.players.on_the_ball`); on a held frame the ball is in
    flight and no one is on it, so the layer rings, in the ink of that ring, the player who played
    it, the one on the ball when it was judged. Positions are read off the tracked point, or off
    each body's extent where the players carry x_min and x_max, a body marked `imputed` drawing
    its part dashed; with `bodies`, the extents of the bodies the match has cached
    (`Scene.bodies`, the 3D viewer's own, read as `extents` puts them on the tracking), and the
    tracked point wherever it has none. A moved frame is read live, on itself, a moved player's
    body taken with him and imputed, and the provider's outcome is not offered on it.

    line       the line, keyed by when it was judged
    setter     the defender whose body sets the line
    positions  the attackers in an offside position, their rings and their lines
    carrier    on a held frame, the player who played the ball, ringed as the tokens ring the one
               on it
    held       hold from a pass, a shot or a free kick to the next touch; False reads frames live
    tags       the words on the pitch, off by default, since the legend keys every mark: "At the
               pass" or "At the shot" over a held line, and "Offside position" over each of
               those attackers but one the provider called, for a reader a red ring alone does
               not stand out to on a red or a green shirt (WCAG 2.1, SC 1.4.1)
    called     "Called offside" over the receiver of a pass the provider labelled offside
               (`pass_outcome`, specification p. 42), credited as the provider's
    bodies     read the positions off the players' bodies where the match has them cached;
               False reads the tracked point everywhere
    """

    name = "offside"
    citation = ("Law 11, IFAB Laws of the Game 2024/25, on the tracking and the touches of "
                "SkillCorner's dynamic events")
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_offside.py::"
        "test_it_matches_a_frame_by_frame_reading_of_the_law_on_a_real_match",
    )
    # the line, the defender who sets it and every attacker past it read as one: one player's
    # ring alone would leave the others' front lines without theirs
    whole = True

    def __init__(self, line: bool = True, setter: bool = True, positions: bool = True,
                 carrier: bool = True, held: bool = True, tags: bool = False,
                 called: bool = True, bodies: bool = True) -> None:
        self.line, self.setter, self.positions, self.carrier = line, setter, positions, carrier
        self.held, self.tags, self.called, self.bodies = held, tags, called, bodies

    def credit(self) -> str:
        return "Offside positions by trackviz, Law 11 on the tracking"

    def title(self, ctx: Context) -> str:
        r = self._read(ctx)
        if isinstance(r, str):
            return r
        return f"{TITLE} at the {r.held}" if r.held else TITLE

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        r = self._read(ctx)
        if isinstance(r, str):
            return (Marks(marks=(), style="offside_line"),)
        rows, w = r.rows, ctx.match.pitch_width / 2
        ids = rows["player_id"].to_numpy()
        imputed = (rows["imputed"].fillna(False).to_numpy(bool) if "imputed" in rows
                   else np.zeros(len(rows), bool))
        setter, flagged = rows["sets_line"].to_numpy(bool), rows["offside"].to_numpy(bool)
        by_body = rows["line_by"].iloc[0] == "defender"
        line_x = float(rows["line_x"].iloc[0])
        dashed = "estimated" if by_body and imputed[setter].any() else None
        out: list[Output] = []
        when = f"at the {r.held}" if r.held else "now"
        if self.line:
            marks = [Mark("line", np.array([(line_x, -w), (line_x, w)]),
                          text=f"As judged {when}")]
            if r.held and self.tags:
                # over the touchline at the end of the line the players stand furthest from
                at = ctx.players[["x", "y"]].to_numpy(float)
                ends = [min(np.hypot(*(at - (line_x, s * w)).T), default=np.inf) for s in (1, -1)]
                side = 1.0 if ends[0] >= ends[1] else -1.0
                marks.append(Mark("label", np.array([(line_x, side * (w + LABEL_RISE_M))]),
                                  text=f"At the {r.held}"))
            out.append(Marks(marks=tuple(marks), style="offside_line", provenance=dashed,
                             heading="Offside line"))
        if self.setter and by_body:
            out.append(PerPlayer(values=pd.Series(True, index=ids[setter]), style="offside_line",
                                 provenance=dashed, heading="Sets the line"))
        for body, prov in ((~imputed, None), (imputed, "estimated")):
            pick = flagged & body
            if self.positions and pick.any():
                fronts = rows["front_x"].to_numpy(float)[pick]
                out.append(PerPlayer(values=pd.Series(True, index=ids[pick]),
                                     style="offside_position", provenance=prov,
                                     heading="In an offside position"))
                out.append(Marks(marks=tuple(Mark("line", np.array([(x, -w), (x, w)]),
                                                  text=f"Furthest point {when}") for x in fronts),
                                 style="offside_position", provenance=prov,
                                 heading="Offside position"))
        if self.carrier and r.held:
            out.append(PerPlayer(values=pd.Series({int(r.touch["player_id"]): True}), style="ink",
                                 heading=f"Played the {r.held}"))
        # one word per player: the provider's call over its receiver, the layer's over the rest
        receiver = self._called(ctx, r)
        tagged = ids[flagged & (ids != receiver)] if self.tags else ids[:0]
        if len(tagged):
            out.append(PerPlayer(values=pd.Series("Offside position", index=tagged),
                                 style="offside_position"))
        if receiver is not None:
            out.append(PerPlayer(values=pd.Series({receiver: "Called offside"}),
                                 style="offside_position", provenance="provider model"))
        return tuple(out) or (Marks(marks=(), style="offside_line"),)

    def _read(self, ctx: Context) -> _Reading | str:
        """The frame's reading, or why there is none, in words for the title."""
        scene = ctx.scene
        if scene is None:
            raise ValueError("the offside layer reads the match's touches: serve the frame from "
                             "a trackviz.scene.Scene")
        t = int(ctx.frame["frame_id"])
        at, read, held = scene.offside_reading
        if t >= len(at) or at[t] < 0:
            if t < len(at) and not scene.in_play[t]:
                return "No offside positions while the ball is out of play"
            return "No offside positions until a team plays the ball"
        live = bool(ctx.moved) or not self.held
        f = t if live else int(read[t])
        players = ctx.players if f == t else scene.between(f, f)
        if self.bodies:
            players = _on_bodies(players, scene, f, ctx.moved)
        ball_x = ctx.frame["ball_x"] if f == t else scene.frames["ball_x"].get(f, np.nan)
        touch = scene.touches.iloc[at[t]]
        keys = pd.DataFrame({"frame_id": [f], "ball_x": [ball_x],
                             "ball_poss_team_id": pd.array([touch["team_id"]], dtype="Int64"),
                             "ball_poss_player_id": pd.array([touch["player_id"]], dtype="Int64")})
        rows = positions(keys, players, ctx.match)
        if rows.empty or rows["line_by"].iloc[0] is None:
            return ("No offside positions: the ball or the players are not tracked when it is "
                    "judged")
        return _Reading(f, None if live else held[t], touch, rows)

    def _called(self, ctx: Context, r: _Reading) -> int | None:
        """The receiver of the pass a held frame reads, when the provider labelled it offside."""
        if not self.called or ctx.moved or r.held != "pass":
            return None
        ev = ctx.scene.events
        hit = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass")
                 & (ev["player_id"] == r.touch["player_id"]) & (ev["frame_end"] == r.frame)
                 & (ev["pass_outcome"] == "offside")]
        if hit.empty or pd.isna(hit["player_targeted_id"].iloc[0]):
            return None
        return int(hit["player_targeted_id"].iloc[0])
