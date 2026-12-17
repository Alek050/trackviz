"""What the page's port of pitch control (pitch_control.js, on _databallpy.js) reads once per match:
the layer's grid and its choice of velocity, and databallpy 0.8.1's limits that are keyword defaults
of its functions, the influence radius's floor and cap in metres and the top speed in m/s
(databallpy/features/pitch_control.py:37, :61). The three constants that live in the library's
function bodies are written once in _databallpy.js. The port needs no input of its own: the frame
carries the positions, both velocities, the ball and the cache's row order."""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

# Home control, in [0, 1]. Over the 592 moved frames of check_ports.py at --frames 12 --seed 7 and
# --frames 25 --seed 11 the port sits at most 7.8e-16 from the layer, with 83.5 and 84.4 % of the
# cells to the bit. All of it is float rounding: V8's exp, atan2, cos and sin against glibc's, and
# the covariance's BLAS products and LAPACK inverse against the port's closed form, each a last bit
# of one player's influence, summed over his team and taken through the sigmoid. 4e-15 is five
# times the largest gap, for frames the check has not sampled.
TOLERANCE = {"value": 4e-15}


def grid(cell_m: float, match: Match) -> dict:
    """The grid the layer lays over the match's pitch, cell centres in metres, touchline to
    touchline (trackviz/pitch_control.py:70-75)."""
    length, width = match.pitch_length, match.pitch_width
    nx, ny = (int(round(s / cell_m)) + 1 for s in (length, width))
    return {"x": np.linspace(-length / 2, length / 2, nx).tolist(),
            "y": np.linspace(-width / 2, width / 2, ny).tolist()}


def databallpy() -> dict:
    """databallpy's limits on a player's influence, read off its functions' signatures."""
    from databallpy.features.pitch_control import (calculate_scaling_matrix,
                                                   get_pitch_control_surface_radius)
    radius = inspect.signature(get_pitch_control_surface_radius).parameters
    speed = inspect.signature(calculate_scaling_matrix).parameters
    return {"min_r": radius["min_r"].default, "max_r": radius["max_r"].default,
            "max_speed": speed["max_speed"].default}


def static(layer: Layer, match: Match) -> dict:
    """The port's numbers for `layer` on `match`: grid, velocity choice and databallpy's limits."""
    return {**grid(layer.cell_m, match), "causal": layer.causal, **databallpy()}
