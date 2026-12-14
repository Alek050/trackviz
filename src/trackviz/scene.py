"""A match loaded once, served frame by frame as the `trackviz.layers.Context` every layer reads.

The figure, the video and the 3D viewer all ask for frames of one match many times over, so the
sheet, the cached frames and players (with their velocities, `trackviz.cache`), the dynamic events
and the phases, both un-mirrored onto the tracking (`trackviz.events`, `trackviz.phases`), and the
match's timeline are read once, and what a layer reads across the whole match, the phase under way
at each frame, the ball's touches and the offside layer's reading of every frame
(`trackviz.offside`), is built the first time it is asked for, as the bodies' extents that layer
reads are read from the cache, in a match whose bodies have been built. The players of a frame,
or of a stretch of frames for a trail, are a slice of the players table sorted by frame, found by
binary search, so serving a frame does not scan the match.

    scene = Scene.load(match_id)
    ctx = scene.at(frame_id)       # the frame, its 22 players, the events under way, the scene
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from . import cache, events, offside, phases, pose, timeline
from .io import Match
from .io import skillcorner as sc
from .io.skillcorner import Root
from .layers import Context


@dataclass(frozen=True, eq=False)
class Scene:
    """One match's tables, ready to serve frames. `players` is sorted by frame_id; `marks` is the
    match's timeline (`trackviz.timeline`), its goals counted for the team they count for;
    `phases` are its phases of play, none for a scene built without them; `root` is where its
    data and cache were read from."""

    match: Match
    frames: pd.DataFrame
    players: pd.DataFrame
    events: pd.DataFrame
    marks: pd.DataFrame
    phases: pd.DataFrame = field(default_factory=pd.DataFrame)
    root: Root = None

    @classmethod
    def load(cls, match_id: int | str, root: Root = None) -> Scene:
        """The match's sheet, its cached frames and players, its events and phases un-mirrored and
        its timeline."""
        match = sc.read_match(match_id, root)
        frames = cache.load(match_id, "frames", root=root).set_index("frame_id", drop=False)
        players = cache.load(match_id, "players", root=root).sort_values(
            "frame_id", kind="stable", ignore_index=True)
        raw, play = sc.read_events(match_id, root=root), sc.read_phases(match_id, root=root)
        marks = timeline.timeline(match, play, raw)
        return cls(match, frames, players, events.unmirror(raw), marks, phases.unmirror(play),
                   root)

    @cached_property
    def bodies(self) -> pd.DataFrame | None:
        """Each player's body extent along x on every tracked frame, as the offside layer reads it
        (`trackviz.offside.extents`), sorted by frame_id: read the first time it is asked for, in
        a match whose bodies the 3D viewer's build of the whole match has cached from the tracking
        and the pose as they are now; None in any other, and in a scene built by hand where no
        open data is on disk."""
        try:
            target = cache.path("bodies", self.match.match_id, self.root)
        except FileNotFoundError:
            return None
        if not cache.fresh(target, pose.body_sources(self.match.match_id, self.root)):
            return None
        return pd.read_parquet(target)

    def bodies_at(self, frame_id: int) -> pd.DataFrame | None:
        """The rows of `bodies` on `frame_id`, found by binary search; None where the match has
        none cached."""
        if self.bodies is None:
            return None
        ids = self.bodies["frame_id"].to_numpy()
        lo, hi = np.searchsorted(ids, frame_id, "left"), np.searchsorted(ids, frame_id, "right")
        return self.bodies.iloc[lo:hi]

    @cached_property
    def phase_rows(self) -> np.ndarray:
        """(n,) the position in `phases` of the phase under way at each frame, the earlier where
        two share it, -1 where none does, from frame 0 to the last tracked one
        (`trackviz.phases.frame_lookup`)."""
        n = int(self.frames["frame_id"].max()) + 1
        out = np.full(n, -1)
        if len(self.phases):
            lookup, _ = phases.frame_lookup(self.phases)
            out[:min(n, len(lookup))] = lookup[:n]
        return out

    def in_possession(self, frame_id: int) -> int | None:
        """The id of the team in possession in the phase under way at `frame_id`, the earlier
        where two phases share it; None while the ball is out of play."""
        rows = self.phase_rows
        if frame_id >= len(rows) or rows[frame_id] < 0:
            return None
        return int(self.phases["team_in_possession_id"].iloc[rows[frame_id]])

    @cached_property
    def in_play(self) -> np.ndarray:
        """(n,) True on the frames a phase of play covers: "phases of play are only defined when
        the ball is in play" (`trackviz.phases`)."""
        return self.phase_rows >= 0

    @cached_property
    def touches(self) -> pd.DataFrame:
        """The ball's events on the tracking's clock (`trackviz.offside.touches`): each player
        possession's start and its pass, shot or clearance, a touch at each free kick, and a stop
        wherever the ball goes out of play."""
        possessions = self.events[self.events["event_type"] == "player_possession"]
        return offside.touches(possessions, self.in_play, self.frames, self.players, self.match)

    @cached_property
    def offside_reading(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How the offside layer reads every frame (`trackviz.offside.reading`): the touch each is
        judged at, the frame it reads and the play that holds it."""
        return offside.reading(self.touches, len(self.in_play))

    @cached_property
    def passing_moments(self) -> pd.Series:
        """The frame each option, run and possession of the match was valued at, by event_id, NaN
        where there is none (`trackviz.events.passing_moments`)."""
        return events.passing_moments(self.events)

    def passing_moment(self, event_id: str) -> int | None:
        """The frame an option, a run or a possession was valued at, its passing moment, to draw
        the figure there; None where it has none, a possession that ends in no pass say. An id
        that is not an event of the match raises, as `at` does a frame that is not tracked."""
        if event_id not in self.passing_moments.index:
            raise KeyError(f"{event_id!r} is not an event of match {self.match.match_id}")
        frame = self.passing_moments[event_id]
        return None if pd.isna(frame) else int(frame)

    def at(self, frame_id: int, moved: frozenset[int] = frozenset()) -> Context:
        """The context of `frame_id`: its frames row, its players and the events under way."""
        if frame_id not in self.frames.index:
            raise KeyError(f"frame {frame_id} is not a tracked frame of match "
                           f"{self.match.match_id}")
        return Context(self.match, self.frames.loc[frame_id], self.between(frame_id, frame_id),
                       events.active(self.events, frame_id), moved, self)

    def between(self, first: int, last: int) -> pd.DataFrame:
        """The players' rows from frame `first` to frame `last`, both included."""
        ids = self.players["frame_id"].to_numpy()
        lo, hi = np.searchsorted(ids, first, "left"), np.searchsorted(ids, last, "right")
        return self.players.iloc[lo:hi]

    def score(self, frame_id: int) -> dict[str, int]:
        """The goals each side has by `frame_id`, a goal counting from the frame it is scored on."""
        goals = self.marks[(self.marks["kind"] == "goal") & (self.marks["frame_start"] <= frame_id)]
        side = {v: k for k, v in self.match.team_ids.items()}
        counted = goals["team_id"].map(side).value_counts()
        return {s: int(counted.get(s, 0)) for s in ("home", "away")}

    def clock(self, frame_id: int) -> str:
        """The match clock at `frame_id` as a broadcast shows it: the half and minutes:seconds."""
        row = self.frames.loc[frame_id]
        minutes, seconds = divmod(int(row["clock_s"]), 60)
        return f"{int(row['period'])}H {minutes:02d}:{seconds:02d}"
