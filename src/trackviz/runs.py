"""Off-ball runs as SkillCorner records them (Dynamic Events specification, pp. 6-7 and 24-25),
drawn as the viewer draws them: the runner's own path from the tracking, in the ink of what takes
no side, never dashed, since every point of it is tracked.

A run under way at the frame is two paths, the part run so far as the viewer's comet, thin and
faint at its tail, and the rest of it as a faded comet of its own, thin at the runner and round at
its end, both bold, since the runs are the figure's point (`trackviz.viz.paths`). A runner's next
run, if it starts within `ahead_s` after the frame, is what happened next: a faded path from where
he stands now to where the run ends, the ghost comet that becomes the run's comet as he runs it.
Each run's type is a word, the provider's subtype in the words of its articles, a coming run's
after "Next:", and never the runner's name, which a figure sets by him when asked for words; no
ring is drawn under him. Runs are the provider's events, so they are not offered on a moved frame.

The provider values a run as it values a passing option, at the passing moment (Dynamic Events
specification, p. 10), and delivers that frame on the option the run made
(`trackviz.events.passing_moments`). Two keywords, off by default, draw a run as the options
draw theirs: `moment` draws each run at full strength on its passing moment and at MOMENT_FADE of
it on every other frame, and keeps a run on until that moment when it comes after the run ends,
as it does on a minority of runs; `values` lists the run's xThreat, xPass and whether it was
targeted or received in the table of its runner's word, off the pitch.

    out = layers.run(layers.get("runs", moment=True, values=True), scene.at(28183))
"""
from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .layers import Context, Layer, Output, Paths, PerPlayer, register
from .passing_options import MOMENT_FADE, outcome

if TYPE_CHECKING:
    from .scene import Scene

AHEAD_S = 5.0
# the run's own values, as the passing options' table names them, and their formats; the
# provider's dangerous is xThreat above 0.02 (p. 67), which the xT column already says
TABLE = {"xT": ".3f", "xPass": ".0%", "Outcome": ""}
# the provider's subtypes in the words of its run-type articles
WORDS = {"behind": "Run in behind", "coming_short": "Coming short",
         "cross_receiver": "Cross receiver", "dropping_off": "Dropping off", "overlap": "Overlap",
         "pulling_half_space": "Pulling half-space", "pulling_wide": "Pulling wide",
         "run_ahead_of_the_ball": "Run ahead of the ball", "support": "Support",
         "underlap": "Underlap"}


def runs(ctx: Context, ahead_s: float = AHEAD_S,
         hold: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The off-ball runs under way at the context's frame, and those starting in the `ahead_s`
    seconds after it in the same period, each a row of the scene's events whose runner is on the
    frame; with `hold`, a run is under way until its passing moment where that comes after its
    end."""
    scene = _scene(ctx)
    ev = scene.events
    on = set(ctx.players["player_id"])
    r = ev[(ev["event_type"] == "off_ball_run") & ev["player_id"].isin(on)]
    t = int(ctx.frame["frame_id"])
    end = r["frame_end"]
    if hold and not r.empty:
        end = np.fmax(end, r["event_id"].map(scene.passing_moments))
    now = r[(r["frame_start"] <= t) & (t <= end)]
    fr = scene.frames
    soon = fr.loc[(fr["period"] == ctx.frame["period"]) & (fr["frame_id"] > t)
                  & (fr["clock_s"] <= float(ctx.frame["clock_s"]) + ahead_s), "frame_id"]
    later = r[r["frame_start"].isin(set(soon))] if ahead_s > 0 else r.iloc[:0]
    return now, later


def _values(r: pd.DataFrame) -> pd.DataFrame:
    """Each run's own values by its runner, as the provider stamps them at the passing moment:
    xThreat, xPass, and "Received", "Targeted" or NOT_TARGETED for what came of it, as a passing
    option's (`trackviz.passing_options.outcome`)."""
    return pd.DataFrame({
        "xT": r["xthreat"].to_numpy(float), "xPass": r["xpass_completion"].to_numpy(float),
        "Outcome": outcome(r)}, index=r["player_id"].astype(int).to_numpy())


def _scene(ctx: Context) -> Scene:
    if ctx.scene is None:
        raise ValueError("runs read the match's events and tracking: serve the frame from a "
                         "trackviz.scene.Scene")
    return ctx.scene


@register
class OffBallRuns(Layer):
    """The off-ball runs at the frame: Paths of each run under way, the part run so far and the
    rest of it apart, Paths of the runs that start in the next `ahead_s` seconds from where their
    runners stand, and a PerPlayer of each run's type as a word by its runner.

    ahead_s   seconds after the frame whose runs are drawn as what happened next; 0 draws none
    subtypes  the provider's subtypes drawn, by its names (WORDS); None for all ten
    players   the runners drawn, by id; None for every one
    words     each run's type as a word by its runner
    moment    each run at full strength on its passing moment and faded off it, and kept on until
              that moment
    values    the run's xT, xPass and Outcome in its runner's table, the run under way
              before a coming one; listed by the runner's word, so it needs `words`
    """

    name = "runs"
    citation = ("SkillCorner's off-ball runs and their subtypes (Dynamic Events specification, "
                "pp. 6-7 and 24-25), drawn on the tracking")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = False
    pinned_by = (
        "tests/test_runs.py::"
        "test_on_a_real_frame_a_run_is_full_on_its_passing_moment_with_the_provider_s_values",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def __init__(self, ahead_s: float = AHEAD_S, subtypes: Collection[str] | None = None,
                 players: Collection[int] | None = None, words: bool = True,
                 moment: bool = False, values: bool = False) -> None:
        if ahead_s < 0:
            raise ValueError("ahead_s is seconds, 0 or more")
        unknown = set(subtypes or ()) - set(WORDS)
        if unknown:
            raise ValueError(f"subtypes are named {', '.join(WORDS)}, not "
                             f"{', '.join(sorted(unknown))}")
        if values and not words:
            raise ValueError("a run's values are listed by its runner's word: keep words=True")
        self.ahead_s, self.words, self.moment, self.values = ahead_s, words, moment, values
        self.subtypes = None if subtypes is None else frozenset(subtypes)
        self.players = None if players is None else frozenset(players)

    def credit(self) -> str:
        return "Off-ball runs by SkillCorner"

    def title(self, ctx: Context) -> str:
        now, later = self._runs(ctx)
        if now.empty and later.empty:
            return "No off-ball runs at this moment"
        return "Off-ball runs"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        now, later = self._runs(ctx)
        t = int(ctx.frame["frame_id"])
        out: list[Output] = []
        parts = ((now, None, t, "Run so far"), (now, t, None, "Rest of the run"),
                 (later, t, None, f"Next run, within {self.ahead_s:g} s"))
        for r, first, last, heading in parts:
            points = self._points(ctx, r, first, last) if not r.empty else None
            if points is not None and not points.empty:
                if self.moment:
                    points["strength"] = points["player_id"].map(self._strengths(ctx, r))
                out.append(Paths(points=points, style="runs", bold=True, heading=heading))
        if self.words and out:
            said = {int(p): WORDS[s] for p, s in zip(now["player_id"], now["event_subtype"])}
            for p, s in zip(later["player_id"], later["event_subtype"]):
                said[int(p)] = " · ".join(filter(None, (said.get(int(p)), f"Next: {WORDS[s]}")))
            values = pd.Series(said, dtype=object)
            if self.values:
                cells = _values(pd.concat([now, later]).drop_duplicates("player_id"))
                out.append(PerPlayer(values=values, style="runs", cells=cells.reindex(
                    values.index), table=TABLE))
            else:
                out.append(PerPlayer(values=values, style="runs"))
        if not out:
            out.append(Paths(points=pd.DataFrame(columns=["player_id", "frame_id", "x", "y"],
                                                 dtype=float), style="runs"))
        return tuple(out)

    @staticmethod
    def _strengths(ctx: Context, r: pd.DataFrame) -> dict[int, float]:
        """Each runner's strength: full on his run's passing moment, MOMENT_FADE off it and on a
        run that has none."""
        moment = r["event_id"].map(_scene(ctx).passing_moments).to_numpy(float)
        full = moment == int(ctx.frame["frame_id"])
        return dict(zip(r["player_id"].astype(int), np.where(full, 1.0, MOMENT_FADE)))

    def _runs(self, ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Each runner's run under way and his next run, kept to the subtypes and players asked
        for. Where one run of a runner hands over to the next, the two overlap for a few frames
        and the later is the one under way, so his word, his row and his path read one run."""
        now, later = runs(ctx, self.ahead_s, hold=self.moment)

        def keep(r: pd.DataFrame) -> pd.DataFrame:
            if self.subtypes is not None:
                r = r[r["event_subtype"].isin(self.subtypes)]
            return r if self.players is None else r[r["player_id"].isin(self.players)]
        cur = keep(now).sort_values("frame_start", kind="stable").drop_duplicates(
            "player_id", keep="last")
        nxt = keep(later).sort_values("frame_start", kind="stable").drop_duplicates("player_id")
        return cur, nxt

    @staticmethod
    def _points(ctx: Context, r: pd.DataFrame, first: int | None,
                last: int | None) -> pd.DataFrame:
        """Each run's tracked path, one path per run under its runner's id: from `first`, or the
        run's own start, to `last`, or the run's own end."""
        parts = []
        for row in r.itertuples():
            a = int(row.frame_start) if first is None else first
            b = int(row.frame_end) if last is None else last
            p = _scene(ctx).between(a, b)
            parts.append(p.loc[p["player_id"] == row.player_id, ["player_id", "frame_id", "x",
                                                                  "y"]])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["player_id", "frame_id", "x", "y"], dtype=float)
