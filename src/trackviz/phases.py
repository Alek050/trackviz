"""Phases of play placed on the tracking.

A phase spans frame_start to frame_end and carries the team in possession, both teams' phase types
and where it starts and ends. Those coordinates are mirrored like the events', each row for its own
team to attack +x, and the same half-turn with the row's `attacking_side` puts them on the tracking.

Phases can share a frame at a boundary; the earlier phase keeps it, and `frame_lookup` counts how
many frames that happens to.

The phases also give the dynamic events' view of possession: `possession` stamps it on the frames,
where the tracking's own per-frame column can already name the other team around a contested ball
(`trackviz.offside`). A frame outside every phase gets none, since "phases of play are only defined
when the ball is in play" (the provider's Phases of Play CSV specification).

`Phases` draws the phase under way as the rest of a figure's context reads, off the pitch: in the
legend, its words heading a key, the point where the phase began, the ball's spot at its first
frame. A phase is the provider's model, so it is not offered on a moved frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import events
from .layers import Context, Layer, Mark, Marks, register

# the provider's phase types in the words of its specification (pp. 18-20); a block names the
# team out of possession, every other type pairs one to one with its own
IN_POSSESSION = {"build_up": "build-up", "create": "create", "finish": "finish",
                 "direct": "direct play", "quick_break": "quick break",
                 "transition": "transition", "set_play": "set play", "chaotic": "chaotic play"}
BLOCKS = {"high_block": "a high block", "medium_block": "a medium block",
          "low_block": "a low block"}


def unmirror(phases: pd.DataFrame) -> pd.DataFrame:
    """A copy of `phases` with its start and end positions in the tracking's frame."""
    return events.unmirror(phases)


def frame_lookup(phases: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Frame -> row position in `phases` (-1 outside every phase), and the count of frames two
    phases share. Rows without frames are skipped."""
    spans = phases[["frame_start", "frame_end"]].dropna().astype(int)
    n = int(spans.frame_end.max()) + 1 if len(spans) else 0
    lookup, cover = np.full(n, -1, dtype=np.int32), np.zeros(n, dtype=np.int16)
    for i, (a, b) in zip(phases.index.get_indexer(spans.index), spans.itertuples(index=False)):
        lookup[a:b + 1] = np.where(lookup[a:b + 1] < 0, i, lookup[a:b + 1])
        cover[a:b + 1] += 1
    return lookup, int((cover > 1).sum())


def possession(frames: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """A copy of `frames` whose `ball_poss_team_id` is the team in possession of the phase covering
    each frame, null where none does: the ball is out of play there."""
    lookup, _ = frame_lookup(phases)
    f = frames["frame_id"].to_numpy()
    row = np.where(f < len(lookup), lookup[np.minimum(f, len(lookup) - 1)], -1)
    team = pd.Series(phases["team_in_possession_id"].to_numpy(), dtype="Int64")
    # row -1 reindexes to null
    return frames.assign(ball_poss_team_id=team.reindex(row).array)


def words(phase: pd.Series, team: str) -> str:
    """The phase in words, the team in possession first, by its short name on the match sheet:
    "<team>: create against a medium block", "<team>: quick break"."""
    said = IN_POSSESSION.get(phase["team_in_possession_phase_type"],
                             str(phase["team_in_possession_phase_type"]).replace("_", " "))
    block = BLOCKS.get(phase["team_out_of_possession_phase_type"])
    return f"{team}: {said}" + (f" against {block}" if block else "")


@register
class Phases(Layer):
    """The phase of play under way at the frame, as one Marks: the point where it began, headed in
    the legend by the phase in words."""

    name = "phases"
    citation = ("SkillCorner's phases of play (Phases of Play CSV specification; Dynamic Events "
                "specification, pp. 18-20)")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = False
    pinned_by = (
        "tests/test_phases.py::test_right_to_left_phases_start_on_the_ball_only_once_turned",
        "tests/test_phases.py::"
        "test_the_phase_layer_heads_its_key_with_the_phase_and_marks_where_it_began_on_the_ball",
        "tests/test_data_contract.py::"
        "test_every_match_fills_the_columns_the_provider_s_layers_read",
    )

    def credit(self) -> str:
        return "Phases of play by SkillCorner"

    def title(self, ctx: Context) -> str:
        if self._phase(ctx) is None:
            return "No phase of play while the ball is out of play"
        return "Phase of play"

    def compute(self, ctx: Context) -> Marks:
        phase = self._phase(ctx)
        if phase is None:
            return Marks(marks=(), style="phase")
        start = phase[["x_start", "y_start"]].to_numpy(float)
        marks = (Mark("point", start[None], text="Where the phase began"),) \
            if np.isfinite(start).all() else ()
        return Marks(marks=marks, style="phase", heading=words(phase, self._team(ctx, phase)))

    @staticmethod
    def _phase(ctx: Context) -> pd.Series | None:
        """The phase under way, the earlier where two share the frame; None out of play."""
        if ctx.scene is None:
            raise ValueError("the phases are the match's: serve the frame from a "
                             "trackviz.scene.Scene")
        f = int(ctx.frame["frame_id"])
        rows = ctx.scene.phase_rows
        return None if f >= len(rows) or rows[f] < 0 else ctx.scene.phases.iloc[rows[f]]

    @staticmethod
    def _team(ctx: Context, phase: pd.Series) -> str:
        side = "home" if phase["team_in_possession_id"] == ctx.match.team_ids["home"] else "away"
        return ctx.match.sheet.get(f"{side}_team", {}).get("short_name", side)
