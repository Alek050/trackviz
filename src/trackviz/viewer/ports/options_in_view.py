"""What the page's port of `trackviz.player_view.OptionsInView` (options_in_view.js) reads besides
the frame: the constants once per match and, per tracked frame, what does not move with a player.

Per frame, read off the real frame, each player by his slot: the passer (`player_view.passer` on
the live options), his head as the pose measures it (`player_view.from_pose`), each player's
shoulders from the pose, and each player's direction of travel where he runs at
`orientation.MIN_SPEED_MS` or more (`orientation.from_velocity` on the frame's own rows, as
`player_view.from_run` reads a moved frame), every angle in radians and NaN where missing. A move
keeps each player's velocity, so the direction of travel is the moved frame's own. It comes from
here and not from the port because numpy's arctan2 on the cache's float32 velocities is glibc's
atan2f, which is not correctly rounded, so no arithmetic in the port gives its bits. A player with
neither shoulders nor a run faces the tracking ball from where he stands, which the port works out.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ... import orientation, player_view, vision
from ...passing_options import live

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Context, Layer

# value: float noise. Which lattice points count, and the order of every sum and product, are
# numpy's own (options_in_view.js), so the port leaves the layer only where V8's sin, cos, atan2,
# exp and acos leave glibc's, by an ulp each. A point counted on one side alone would move a value
# by that point's field over the region's point count, far past this bound, which is there to
# catch it.
TOLERANCE = {"value": 1e-12}


def static(layer: Layer, match: Match) -> dict:
    """The layer's settings, its region's sizes, and the vision model's constants as the layer's
    `Vision` holds them, keyed as the page's `D.vision`."""
    v = vision.Vision(0.0, 0.0, 0.0, 0.0, (match.pitch_length, match.pitch_width))
    return {"occlusion": bool(layer.occlusion), "estimated": bool(layer.estimated),
            "causal": bool(layer.causal), "step": float(layer.step),
            "disc": player_view.DISC_M, "tube": player_view.TUBE_M, "sum_block": np.getbufsize(),
            "vision": {"half_angle": float(v.half_angle), "sigma_r": vision.SIGMA_R_M,
                       "sigma_a": vision.SIGMA_A_RAD,
                       "radial": [vision.RADIAL_SPEED_GAIN, vision.RADIAL_SPEED_BASE,
                                  vision.RADIAL_SPEED_CAP],
                       "angular": [vision.ANGULAR_SPEED_GAIN, vision.ANGULAR_SPEED_BASE,
                                   vision.ANGULAR_SPEED_CAP],
                       "width": v.human_width_m, "depth": v.human_depth_m,
                       "alpha": v.max_occlusion_alpha, "sigma_occ": vision.OCCLUSION_SIGMA_RAD}}


def inputs(ctx: Context, order: Sequence[int]) -> dict:
    """The passer's slot, None where the frame has no live option, his measured head, and each
    slot's shoulders and direction of travel; with no passer the layer draws nothing and the port
    reads none of them, so they are NaN."""
    ids = [int(i) for i in order]
    me = player_view.passer(ctx, live(ctx))
    if me is None:
        nan = [float("nan")] * len(ids)
        return {"passer": None, "head": float("nan"), "shoulder": nan, "travel": nan}
    run = orientation.from_velocity(ctx.players, 1.0)["head_angle"].to_numpy(float)
    travel = pd.Series(run, index=ctx.players["player_id"].to_numpy())
    return {"passer": ids.index(int(me)),
            "head": float(player_view.from_pose(ctx, "head_angle")[me]),
            "shoulder": player_view.from_pose(ctx, "shoulder_angle").reindex(ids).tolist(),
            "travel": travel.reindex(ids).tolist()}
