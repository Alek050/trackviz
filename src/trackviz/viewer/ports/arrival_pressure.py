"""What the page's port of the pressure on the ball (arrival_pressure.js) reads once per match:
the Fujimura-Sugihara parameters `trackviz.pressure.on_carrier` hands `arrival_times` by default,
the decay in 1/s and the top speed in m/s, the horizon in seconds and the bisection's halvings that
`arrival_times` reads from its module, and the timeline's far end, the output's vmax. The port needs
no input of its own: the frame carries the carrier, the positions and the causal velocities."""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from ... import pressure

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

# Seconds. The port runs the layer's own branches on the same numbers, so the gaps are V8's log1p
# against glibc's, an ulp apart, moving a root of the bisection, which t = -log1p(-alpha p) / alpha
# stretches by 1 / (1 - alpha p) towards the horizon; the bound is a few times what the layer moves
# with every log1p and exp an ulp off (docs/prototypes/viewer3d/check_ports.py).
TOLERANCE = {"value": 2e-14}


def static(layer: Layer, match: Match) -> dict:
    """The model's numbers, the same on every match."""
    defaults = inspect.signature(pressure.arrival_times).parameters
    return {"alpha": defaults["alpha"].default, "vmax": defaults["vmax"].default,
            "horizon_s": pressure.HORIZON_S, "bisections": pressure.BISECTIONS,
            "axis_s": pressure.AXIS_S}
