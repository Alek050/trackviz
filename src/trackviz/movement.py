"""The players' movement, the layer that draws the tracking over time on every frame: where each
player has come from, a trail of the last TRAIL_S seconds, and where each is heading, the velocity
at the frame, drawn as an arrow.

The trail is the tracking itself, read from the scene over that many seconds of match clock before
the frame and inside its period, and only the stretch that runs into the frame: a gap in the
tracking (an untracked broadcast frame, a substitution) or a step faster than
`kinematics.MAX_SPEED_MS` ends it, as it ends a run of the velocities (`kinematics.run_starts`). The
velocity is the centred one the cache keeps for drawing, or with `causal=True` the one a model
reads, which sees only the past and is missing for a run's first second (`trackviz.kinematics`).

Every element is a keyword with a clean default: the seconds of trail, for whom the arrow is drawn
(everyone, no one or the ids given, the trails kept for all) and from which velocity, what each
player did next as a faded path (`ahead_s`, none by default), and for which players. The output's
style is "kit", so each path is drawn in the shirt its player wears (`trackviz.viz.paths`). It is
not offered on a moved frame, where a moved player has no tracked past.

    out = layers.run(layers.get("movement", trail_s=1.5), scene.at(28183))
"""
from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from .kinematics import MAX_SPEED_MS, run_starts
from .layers import Context, Layer, Paths, register

TRAIL_S = 3.0
_TICK = 1e-6        # clock rounding, in seconds


@register
class Movement(Layer):
    """Each player's trail into the frame and velocity at it, as one Paths.

    trail_s   seconds of tracking behind each player
    ahead_s   seconds after the frame drawn as what the player did next, faded; 0 draws none
    arrows    the velocity at the frame, where the players carry one: True for everyone, False for
              no one, or the ids whose arrow is drawn
    causal    the velocity a model reads (only the past) instead of the centred one
    players   the ids to draw, or None for everyone on the pitch
    """

    name = "movement"
    citation = "SkillCorner tracking; velocities by Savitzky-Golay (trackviz.kinematics)"
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "measured"
    recomputes = False
    pinned_by = (
        "tests/test_movement.py::"
        "test_a_real_frame_gives_its_22_the_tracked_rows_of_the_last_three_seconds",
        "tests/test_kinematics.py::test_a_constant_velocity_is_recovered_exactly_edges_included",
    )

    def __init__(self, trail_s: float = TRAIL_S, ahead_s: float = 0.0,
                 arrows: bool | Collection[int] = True, causal: bool = False,
                 players: Collection[int] | None = None) -> None:
        if trail_s < 0 or ahead_s < 0:
            raise ValueError("trail_s and ahead_s are seconds, 0 or more")
        self.trail_s, self.ahead_s, self.causal = trail_s, ahead_s, causal
        self.arrows = arrows if isinstance(arrows, bool) else frozenset(arrows)
        self.players = None if players is None else frozenset(players)

    def credit(self) -> str:
        return "Velocities by trackviz, Savitzky-Golay on SkillCorner tracking"

    def title(self, ctx: Context) -> str:
        return "Player movement"

    def compute(self, ctx: Context) -> Paths:
        rows = self._window(ctx)
        if self.players is not None:
            rows = rows[rows["player_id"].isin(self.players)]
        p = rows.sort_values(["player_id", "frame_id"], kind="stable")
        keep = _into(p, ctx)
        points = p.loc[keep, ["player_id", "frame_id", "x", "y"]].reset_index(drop=True)
        v = ("vx_causal", "vy_causal") if self.causal else ("vx", "vy")
        if self.arrows is not False and set(v) <= set(p.columns):
            now = p["frame_id"].to_numpy() == int(ctx.frame["frame_id"])
            if self.arrows is not True:
                now &= p["player_id"].isin(self.arrows).to_numpy()
            now = now[keep]
            for out, col in zip(("vx", "vy"), v):
                points[out] = np.where(now, p[col].to_numpy(float)[keep], np.nan)
        return Paths(points=points, style="kit")

    def _window(self, ctx: Context) -> pd.DataFrame:
        """The players' rows from trail_s before the frame to ahead_s after it, in its period."""
        if ctx.scene is None:
            return ctx.players
        fr, c = ctx.scene.frames, float(ctx.frame["clock_s"])
        # the second half's clock starts at 45:00, under the first half's added time, and the
        # frame ids run on across the break, so the period bounds the window too
        span = fr.loc[(fr["period"] == ctx.frame["period"])
                      & fr["clock_s"].between(c - self.trail_s - _TICK, c + self.ahead_s + _TICK),
                      "frame_id"]
        return ctx.scene.between(int(span.min()), int(span.max()))


def _into(p: pd.DataFrame, ctx: Context) -> np.ndarray:
    """Which of `p`'s rows, sorted by player and frame, sit on a stretch of tracking that runs
    through the context's frame, so a player not on the pitch at it has none."""
    f, pid = p["frame_id"].to_numpy(), p["player_id"].to_numpy()
    x, y = p["x"].to_numpy(float), p["y"].to_numpy(float)
    broken = np.zeros(max(len(p) - 1, 0), bool)
    if ctx.scene is not None and len(p) > 1:
        clock = ctx.scene.frames["clock_s"].reindex(f).to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            broken = np.hypot(np.diff(x), np.diff(y)) / np.diff(clock) > MAX_SPEED_MS
    run = np.zeros(len(p), int)
    run[run_starts(f, pid, cut=broken)[1:]] = 1
    run = np.cumsum(run)
    return np.isin(run, run[f == int(ctx.frame["frame_id"])])
