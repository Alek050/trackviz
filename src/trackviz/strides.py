"""A stride for a body the pose does not resolve, lent by a measured body of the same data.

The pose gives a body only to the players the camera resolved. For the others the tracking still
says where the player is and how he moves, and the pose matches hold the measured bodies of
players who moved that way. `Library` keeps every measured body in a run of RUN_FRAMES pose
frames or more of its player, its joints from its tracked point, beside what the tracking says of
it there: where its point was and will be at OFFSETS_S, where the ball is and which way it faces.

`dress` gives a body with no pose the joints of the library body that moved as it moves, frame by
frame. Every `period` pose frames, or when a donor's run ends, the NEAREST library bodies by
those displacements are looked up, and of them the one that a frame before was closest, joint by
joint, to what this body was then is taken, so a stride goes on in phase; its run is then
followed frame by frame. A donor in use is kept unless the new one is nearer in displacements by
SWITCH. The joints are turned to the body's own way, set on its tracked point and blended over
BLEND_FRAMES at a change of donor and into the first measured frame after the stretch. They are
joints as the pose's are, so a body dressed in them takes the same fit as a measured one
(`trackviz.avatar`), and stays estimated: nothing here is measured of that player at that moment.

The displacements are read, and the donor turned, in one of two frames. "travel" is the way the
body moves, which holds its speed and its turn; a body slower than WALK_MPS has no way of its own
and is turned to face the ball. "ball" is the direction of the ball from the body, with the
ball's distance as one more feature. Which of the two, whose bodies and how often to look are
measured on covered bodies (docs/research/checks/render3d_strides.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from . import cache, pose
from .io.skillcorner import FPS as TRACKING_FPS, Root
from .kinematics import run_starts
from .orientation import facing_from_axis, wrap

OFFSETS_S = (-0.4, -0.2, 0.2, 0.4)
RUN_FRAMES = 25
NEAREST, SWITCH = 16, 0.9
# A gap of up to GAP_FRAMES between two measured frames is bridged, not dressed, and a change is
# blended over BLEND_FRAMES; a body slower than WALK_MPS has no way of its own, fully from half a
# metre per second below it and not at all from half a metre above. `trackviz.avatar` reads the
# same three.
GAP_FRAMES, BLEND_FRAMES, WALK_MPS = 5, 6, 1.5
# A pose row joins its player's tracked point only when its body lies within FAR_M of it, since
# the pose file follows positions of its own, generated apart from the tracking.
FAR_M = 3.0
# The ball's distance counts a tenth, capped at BALL_M: its far end weighs as a sprint's
# displacement over 0.4 s.
BALL_M, BALL_WEIGHT = 40.0, 0.1
FRAMES = ("travel", "ball")


def catmull_rom(samples: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The rows of `samples`, one per tracking frame, read at the fractional frames `at`."""
    i = np.clip(np.floor(at).astype(int), 0, len(samples) - 1)
    u = (at - i).reshape(-1, *([1] * (samples.ndim - 1)))
    p0, p1, p2, p3 = (samples[np.clip(i + d, 0, len(samples) - 1)] for d in (-1, 0, 1, 2))
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                  + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)


def _read(track: np.ndarray, at: np.ndarray, column: np.ndarray) -> np.ndarray:
    """(B, 2) the points of `track` (T, C, 2), NaN where a column has none, read at fractional
    frame `at` (B,) of column `column` (B,): Catmull-Rom through the four frames round it, an
    outer one that is missing taking its inner neighbour, as at the end of a run."""
    i = np.floor(at).astype(int)
    u = (at - i)[:, None]
    inside = (i >= 0) & (i < len(track))
    p = [np.where((inside & (i + d >= 0) & (i + d < len(track)))[:, None],
                  track[np.clip(i + d, 0, len(track) - 1), column], np.nan) for d in (-1, 0, 1, 2)]
    # on a tracked frame the point is that frame's, whatever the next one holds
    p[2] = np.where(np.isnan(p[2]) & (u == 0), p[1], p[2])
    p0, p3 = np.where(np.isnan(p[0]), p[1], p[0]), np.where(np.isnan(p[3]), p[2], p[3])
    return 0.5 * (2 * p[1] + (p[2] - p0) * u + (2 * p0 - 5 * p[1] + 4 * p[2] - p3) * u ** 2
                  + (3 * p[1] - p0 - 3 * p[2] + p3) * u ** 3)


def _angle(v: np.ndarray) -> np.ndarray:
    return np.arctan2(v[..., 1], v[..., 0])


def _turned(xy: np.ndarray, by: np.ndarray | float) -> np.ndarray:
    """`xy` (..., 2) turned `by` radians about the vertical."""
    c, s = np.cos(by), np.sin(by)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


def features(moves: np.ndarray, ball: np.ndarray, frame: str) -> np.ndarray:
    """What a body is matched on, (..., 8) or (..., 9): its displacements `moves` (..., 4, 2) at
    OFFSETS_S read in `frame`, and in "ball" the ball's weighted distance, `ball` (..., 2) being
    the ball from the body."""
    if frame == "travel":
        return _turned(moves, -_angle(way(moves))[..., None]).reshape(*moves.shape[:-2], 8)
    far = BALL_WEIGHT * np.minimum(np.linalg.norm(ball, axis=-1), BALL_M)
    flat = _turned(moves, -_angle(ball)[..., None]).reshape(*moves.shape[:-2], 8)
    return np.concatenate([flat, far[..., None]], -1)


def way(moves: np.ndarray) -> np.ndarray:
    """(..., 2) a body's velocity from its displacements, metres per second: from 0.2 s before
    to 0.2 s after."""
    return (moves[..., 2, :] - moves[..., 1, :]) / (OFFSETS_S[2] - OFFSETS_S[1])


def displacements(tracked: np.ndarray) -> np.ndarray:
    """(P, N, 4, 2) where each point of `tracked` (P, N, 2), a window's players on its pose
    frames, was and will be at OFFSETS_S. Past either end of the window the point keeps the
    velocity it has there."""
    steps = [round(o * pose.POSE_FPS) for o in OFFSETS_S]
    pad = max(abs(s) for s in steps)
    first, last = tracked[1] - tracked[0], tracked[-1] - tracked[-2]
    before = tracked[0] + np.arange(-pad, 0)[:, None, None] * first
    after = tracked[-1] + np.arange(1, pad + 1)[:, None, None] * last
    wide = np.concatenate([before, tracked, after])
    at = np.arange(len(tracked)) + pad
    return np.stack([wide[at + s] - tracked for s in steps], 2)


@dataclass(frozen=True)
class Library:
    """Measured bodies, a row each, in runs of consecutive pose frames of one player.

    joints     (B, 29, 3) each joint from the body's tracked point, x and y on the pitch's axes
               and z as the pose gives it, metres, in pose.JOINTS order
    err        (B, 29) the provider's uncertainty of each joint, metres
    moves      (B, 4, 2) where the tracked point was and will be at OFFSETS_S, from where it is
    ball       (B, 2) the ball from the tracked point
    facing     (B,) the way the body faces, radians from +x, off its shoulders or its hips
    match, player, frame  (B,) the match, the player and the pose frame of each
    following  (B,) the row of the next pose frame of the same run, -1 at its end
    """

    joints: np.ndarray
    err: np.ndarray
    moves: np.ndarray
    ball: np.ndarray
    facing: np.ndarray
    match: np.ndarray
    player: np.ndarray
    frame: np.ndarray
    following: np.ndarray

    def __len__(self) -> int:
        return len(self.frame)

    @classmethod
    def build(cls, match_id: int, root: Root = None) -> Library:
        """Every measured body of one pose match that sits in a run, from the cached tables."""
        j = pose.load_joints(match_id, root)
        j = j[j.nose_x.notna()].sort_values(["player_id", "pose_frame_id"], ignore_index=True)
        players = cache.load(match_id, "players", ["frame_id", "player_id", "x", "y"], root)
        frames = cache.load(match_id, "frames", ["frame_id", "ball_x", "ball_y"], root)
        f0, ids = int(frames.frame_id.min()), np.sort(players.player_id.unique())
        track = np.full((int(frames.frame_id.max()) - f0 + 1, len(ids) + 1, 2), np.nan)
        track[players.frame_id.to_numpy() - f0, np.searchsorted(
            ids, players.player_id.to_numpy())] = players[["x", "y"]].to_numpy()
        # the ball takes the last column
        track[frames.frame_id.to_numpy() - f0, len(ids)] = frames[["ball_x", "ball_y"]].to_numpy()
        j = j[j.player_id.isin(ids)].reset_index(drop=True)
        column = np.searchsorted(ids, j.player_id.to_numpy())
        at = pose.tracking_frame(j.pose_frame_id.to_numpy()) - f0
        point = _read(track, at, column)
        body = np.stack([j[[f"{name}_{a}" for a in "xyz"]].to_numpy(np.float32)
                         for name in pose.JOINTS], 1)
        # the body is moved onto its tracked point by the mid-hip, or by its joints' mean
        hip = body[:, pose.JOINTS.index("midHip"), :2]
        own = np.where(np.isfinite(hip), hip, np.nanmean(body[..., :2], axis=1))
        body[..., :2] -= own[:, None]
        moves = np.stack([_read(track, at + o * TRACKING_FPS, column) - point
                          for o in OFFSETS_S], 1)
        ball = _read(track, at, np.full(len(j), len(ids))) - point
        side = {n: body[:, pose.JOINTS.index(n), :2] for n in ("lShoulder", "rShoulder", "lHip",
                                                               "rHip")}
        facing = facing_from_axis(*side["lShoulder"].T, *side["rShoulder"].T)
        facing = np.where(np.isfinite(facing), facing,
                          facing_from_axis(*side["lHip"].T, *side["rHip"].T))
        keep = (np.isfinite(moves).all((1, 2)) & np.isfinite(ball).all(1) & np.isfinite(facing)
                & (np.linalg.norm(point - own, axis=1) <= FAR_M))
        player, frame = j.player_id.to_numpy()[keep], j.pose_frame_id.to_numpy()[keep]
        sizes = np.diff(np.r_[run_starts(frame, player), len(frame)])
        long = np.repeat(sizes, sizes) >= RUN_FRAMES
        rows = np.flatnonzero(keep)[long]
        player, frame = player[long], frame[long]
        following = np.arange(1, len(rows) + 1)
        following[np.r_[(player[1:] != player[:-1]) | (frame[1:] != frame[:-1] + 1), True]] = -1
        err = j[[f"{name}_err" for name in pose.JOINTS]].to_numpy(np.float32)[rows] / 100
        return cls(body[rows], err, moves[rows].astype(np.float32),
                   ball[rows].astype(np.float32), facing[rows].astype(np.float32),
                   np.full(len(rows), int(match_id)), player, frame, following)

    @classmethod
    def load(cls, match_ids: list[int] | None = None, root: Root = None) -> Library:
        """The bodies of several pose matches as one library: every pose match by default."""
        parts = [cls.build(m, root) for m in (pose.matches(root) if match_ids is None
                                              else match_ids)]
        starts = np.cumsum([0, *(len(p) for p in parts)])
        following = np.concatenate([np.where(p.following < 0, -1, p.following + s)
                                    for p, s in zip(parts, starts)])
        fields = ("joints", "err", "moves", "ball", "facing", "match", "player", "frame")
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in fields), following)

    @cached_property
    def _features(self) -> dict[str, np.ndarray]:
        return {frame: features(self.moves, self.ball, frame).astype(np.float32)
                for frame in FRAMES}

    @cached_property
    def _trees(self) -> dict:
        return {}

    def _tree(self, frame: str, player: tuple[int, int] | None) -> tuple[cKDTree, np.ndarray]:
        """The tree over the bodies' features in `frame`, and the library row of each of its
        points: every body, or those of one (match, player)."""
        if (frame, player) not in self._trees:
            rows = (np.arange(len(self)) if player is None else
                    np.flatnonzero((self.match == player[0]) & (self.player == player[1])))
            self._trees[frame, player] = (cKDTree(self._features[frame][rows]), rows)
        return self._trees[frame, player]

    def nearest(self, query: np.ndarray, frame: str, player: tuple[int, int] | None = None,
                barred: tuple[int, int, int, int] | None = None, k: int = NEAREST
                ) -> tuple[np.ndarray, np.ndarray]:
        """The `k` library rows whose features in `frame` lie nearest `query`, and how far each
        lies: among every body, or one (match, player)'s. `barred`, a (match, player, first pose
        frame, last), leaves that player's bodies of those frames out."""
        tree, rows = self._tree(frame, player)
        ask = k
        while True:
            far, found = tree.query(query, min(ask, len(rows)))
            far, found = np.atleast_1d(far), rows[np.atleast_1d(found)]
            if barred is not None:
                out = ((self.match[found] == barred[0]) & (self.player[found] == barred[1])
                       & (self.frame[found] >= barred[2]) & (self.frame[found] <= barred[3]))
                far, found = far[~out], found[~out]
            if len(found) >= k or ask >= len(rows):
                return found[:k], far[:k]
            ask *= 4

    def previous(self, row: int) -> int:
        """The row a pose frame before `row` in its run, or `row` itself where its run starts."""
        return row - 1 if row > 0 and self.following[row - 1] == row else row

    def barred(self, row: int, bar: tuple[int, int, int, int] | None) -> bool:
        """Whether `bar`, a (match, player, first pose frame, last), leaves library row `row`
        out."""
        return bool(bar is not None and self.match[row] == bar[0] and self.player[row] == bar[1]
                    and bar[2] <= self.frame[row] <= bar[3])

    def turn(self, row: np.ndarray | int, moves: np.ndarray, ball: np.ndarray, frame: str
             ) -> np.ndarray:
        """How far library body `row` is turned about the vertical to stand for a body with
        displacements `moves` (4, 2) and the ball at `ball` (2,) from it: in "ball" until both
        have the ball the same way; in "travel" until both move the same way, or, slower than
        WALK_MPS, until the donor faces the ball."""
        if frame == "ball":
            return _angle(ball) - _angle(self.ball[row])
        fast = np.clip(np.linalg.norm(way(moves), axis=-1) - (WALK_MPS - 0.5), 0, 1)
        to_ball = _angle(ball) - self.facing[row]
        along = _angle(way(moves)) - _angle(way(self.moves[row]))
        return to_ball + fast * wrap(along - to_ball)


@dataclass(frozen=True)
class Dressed:
    """A window's bodies with no pose, dressed: `joints` (P, N, 29, 3) on the pitch and `err`
    (P, N, 29), NaN where a player was not dressed, and `donor` (P, N), the library row that lent
    each, -1 where none did."""

    joints: np.ndarray
    err: np.ndarray
    donor: np.ndarray

    @property
    def cells(self) -> np.ndarray:
        """(P, N) which player was dressed on which pose frame."""
        return self.donor >= 0


def stretches(seen: np.ndarray) -> list[tuple[int, int]]:
    """The stretches [a, b) of pose frames a player goes with no body, `seen` (P,) saying where he
    has one: those longer than GAP_FRAMES and those that reach an end of the window. A shorter
    gap between two measured frames is bridged from them."""
    edges = np.flatnonzero(np.diff(np.r_[0, (~seen).astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])
            if b - a > GAP_FRAMES or a == 0 or b == len(seen)]


def dress(library: Library, tracked: np.ndarray, ball: np.ndarray, seen: np.ndarray,
          joints: np.ndarray, frame: str = "travel", period: int = 12,
          own: list[tuple[int, int]] | None = None, moves: np.ndarray | None = None,
          barred: list[tuple[int, int, int, int] | None] | None = None) -> Dressed:
    """The joints of a window's bodies with no pose, from the library's measured bodies.

    tracked  (P, N, 2) each player's tracked point on each pose frame
    ball     (P, 2) the ball across the pitch on each
    seen     (P, N) where the pose gives the player a body
    joints   (P, N, 29, 3) those bodies' joints on the pitch, on their tracked point
    frame    "travel" or "ball", the frame a body is matched and turned in
    period   how many pose frames a donor is followed before another is looked for
    own      each player's (match, player) to take his donors among his own bodies, where the
             library holds him; any player's by default
    moves    (P, N, 4, 2) the points' displacements at OFFSETS_S, read off `tracked` when not given
    barred   per player, the (match, player, first pose frame, last) no donor may come from: none
             is looked up there, and a donor's run is left where it reaches them
    """
    if frame not in FRAMES:
        raise ValueError(f"a body is matched in one of {FRAMES}, not in {frame!r}")
    n_frames, n_players = seen.shape
    moves = displacements(tracked) if moves is None else moves
    to_ball = ball[:, None] - tracked
    query = features(moves, to_ball, frame)
    out = np.full((n_frames, n_players, len(pose.JOINTS), 3), np.nan)
    err = np.full((n_frames, n_players, len(pose.JOINTS)), np.nan)
    donor = np.full((n_frames, n_players), -1)

    def lent(row: int, f: int, n: int) -> np.ndarray:
        """Library body `row`'s joints turned to stand for player n on frame f, from his point."""
        body = library.joints[row].astype(float)
        by = library.turn(row, moves[f, n], to_ball[f, n], frame)
        return np.concatenate([_turned(body[:, :2], by), body[:, 2:]], 1)

    for n in range(n_players):
        pool = own[n] if own is not None else None
        if pool is not None and not ((library.match == pool[0])
                                     & (library.player == pool[1])).any():
            pool = None
        bar = barred[n] if barred is not None else None
        for a, b in stretches(seen[:, n]):
            before = (joints[a - 1, n] - np.r_[tracked[a - 1, n], 0]
                      if a and seen[a - 1, n] else None)
            row = old = -1
            since = 0
            for f in range(a, b):
                # a run is followed to its end, or to the first frame barred to this body
                row, old = (-1 if r < 0 or library.following[r] < 0
                            or library.barred(library.following[r], bar)
                            else int(library.following[r]) for r in (row, old))
                if row < 0 or (f - a) % period == 0:
                    found, far = library.nearest(query[f, n], frame, pool, bar)
                    pick = 0
                    if before is not None:
                        # in phase: the body a candidate was a frame ago against the one this
                        # body was, since a candidate's own frame would lag the stride by one
                        back = [library.previous(r) for r in found]
                        back = [r if library.barred(p, bar) else p for r, p in zip(found, back)]
                        gap = [np.nanmean(np.linalg.norm(lent(p, f - 1, n) - before, axis=1))
                               for p in back]
                        pick = int(np.argmin(gap))
                    kept = (np.linalg.norm(library._features[frame][row] - query[f, n])
                            if row >= 0 else np.inf)
                    if far[pick] < SWITCH * kept:
                        old, row, since = row, int(found[pick]), 0
                body = lent(row, f, n)
                since += 1
                if old >= 0 and since <= BLEND_FRAMES:
                    w = since / (BLEND_FRAMES + 1)
                    body = (1 - w) * lent(old, f, n) + w * body
                out[f, n] = body + np.r_[tracked[f, n], 0]
                err[f, n], donor[f, n] = library.err[row], row
                before = body
            if b < n_frames and seen[b, n]:
                after = joints[b, n] - np.r_[tracked[b, n], 0]
                for f in range(max(b - BLEND_FRAMES, a), b):
                    w = (f - (b - BLEND_FRAMES) + 1) / (BLEND_FRAMES + 1)
                    mixed = (1 - w) * (out[f, n] - np.r_[tracked[f, n], 0]) + w * after
                    # a joint only one of the two holds keeps the one that holds it
                    out[f, n] = np.where(np.isnan(mixed), out[f, n],
                                         mixed + np.r_[tracked[f, n], 0])
    return Dressed(out, err, donor)
