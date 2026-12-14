"""Dominant regions: the part of the pitch each team reaches first, each spot given to the nearest
player, the Voronoi regions databallpy, mplsoccer and floodlight draw (Taki & Hasegawa 2000's
dominant region without motion). A space that reads the players' movement is pitch control's
(`trackviz.pitch_control`).

The cells are mplsoccer's (`Pitch.voronoi`), exact polygons cut by the pitch's lines, the players
reflected across them so the cells reach the edges. mplsoccer places a player who stands off the
pitch on its line for the computation, and only for it: the players are drawn where the tracking
has them.

    (out,) = layers.run(layers.get("dominant_regions"), scene.at(28183))
"""
from __future__ import annotations

import numpy as np

from .layers import Context, Layer, Mark, Marks, register


@register
class DominantRegions(Layer):
    """Each player's Voronoi cell, a polygon tied to his team, as one Marks in the kits."""

    name = "dominant_regions"
    citation = "Voronoi dominant regions (Taki & Hasegawa 2000), as mplsoccer computes them"
    licence = "MIT"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_dominant_regions.py::"
        "test_each_point_lies_in_the_cell_of_the_player_nearest_it",
    )

    def credit(self) -> str:
        return "Voronoi regions by mplsoccer"

    def title(self, ctx: Context) -> str:
        return "Space closest to each player"

    def compute(self, ctx: Context) -> Marks:
        from mplsoccer import Pitch
        pitch = Pitch(pitch_type="skillcorner", pitch_length=ctx.match.pitch_length,
                      pitch_width=ctx.match.pitch_width)
        p = ctx.players
        home = (p["team"] == "home").to_numpy()
        cells = pitch.voronoi(p["x"].to_numpy(float), p["y"].to_numpy(float), home)
        return Marks(marks=tuple(Mark("polygon", np.asarray(c, float), team=side)
                                 for side, team in zip(("home", "away"), cells) for c in team),
                     style="kit")
