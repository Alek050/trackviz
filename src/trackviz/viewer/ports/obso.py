"""What the page's port of OBSO (obso.js, on _databallpy.js) reads once per match: pitch control's
numbers for the layer's grid and velocity (ports/pitch_control.py); the layer's team, sigma, alpha
and whether it leaves the offside attackers out; the coefficients of the xG it was built with, the
package's location xG (`trackviz.annealing.package_xg`, which `trackviz.viewer.layers.built` hands
it), read off that xG's closure so the port weighs the cells by the very fit the layer does; the
posts' centres of `trackviz.xg`; Law 11's ball radius and level of `trackviz.offside`; the
percentile of `trackviz.accessible_space.top`; and numpy's buffer size, the cells its sum adds up a
buffer at a time. The port needs no input of its own: the frame carries the possession of the
phase, the player on the ball and the way the home team attacks."""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import numpy as np

from ...accessible_space import TOP_PERCENTILE, Value
from ...offside import BALL_RADIUS_M, LEVEL_M
from ...xg import POST_Y
from .pitch_control import databallpy, grid

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

# Chances per cell, at most 2.7e-4 on the 592 moved frames of check_ports.py at --frames 12
# --seed 7 and --frames 25 --seed 11, so the tolerance is absolute at that scale: the port sits at
# most 6.6e-19 from the layer there, and its vmax 6.3e-20. A cell's gap reaches 4.4e-14 of its own
# value where the layer's formula magnifies a last bit: 1.0 - home control on a cell the attacking
# team barely holds (C 0.010 at the worst), and arccos of a cosine close to 1 where the posts are
# seen at a sliver, wide by the goal line (S 2.1e-14 apart there). The bits come from pitch
# control's rounding (ports/pitch_control.py), V8's exp, acos and pow against glibc's, and the xG
# logit's products, which BLAS fuses. 1e-17 is fifteen times the largest gap, for frames with
# larger values or thinner control.
TOLERANCE = {"value": 1e-17}


def coefficients(xg: Value | None) -> list[float] | None:
    """The coefficients of the package's location xG the layer was built with, (intercept,
    distance, angle); None for a layer without an xG. Any other xG raises: the port computes this
    one alone."""
    if xg is None:
        return None
    if getattr(xg, "__qualname__", "") != "package_xg.<locals>.<lambda>":
        raise ValueError("the page's port of OBSO computes the package's location xG alone "
                         "(trackviz.annealing.package_xg), not the one this layer was given")
    return [float(c) for c in inspect.getclosurevars(xg).nonlocals["coef"]]


def static(layer: Layer, match: Match) -> dict:
    """The port's numbers for `layer` on `match`."""
    return {**grid(layer.cell_m, match), "causal": layer.causal, **databallpy(),
            "team": layer.team, "sigma": layer.sigma, "alpha": layer.alpha,
            "offside": layer.offside, "xg": coefficients(layer.xg), "post_y": POST_Y,
            "ball_radius": BALL_RADIUS_M, "level": LEVEL_M, "top": TOP_PERCENTILE,
            "sum_block": np.getbufsize()}
