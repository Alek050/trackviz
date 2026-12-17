"""What the page's port of Pressing Intensity (pressing_intensity.js) reads. Once per match, the
layer's floor, which a refit may set (`trackviz.refits.floor`), its speed threshold and horizon, and
the reaction time, top speed and sigma that `trackviz.pressing.chances` hands unravelsports 1.2.1
by default. Per frame, the ball's velocity, its step from the frame before over the clock between
them (`trackviz.pressing.ball_velocity`), which reads a frame the page's frame does not carry and
moves with no player."""
from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ... import pressing

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Context, Layer

# Chances and pressures, in [0, 1]; a lane's strength is its chance. The port follows numpy's order
# of operations, so the gaps are V8's acos and exp against glibc's, an ulp apart
# (docs/prototypes/viewer3d/check_ports.py). One ulp of acos at pi moves the time by a defender's
# speed over pi times 4.4e-16, 1.7e-15 s at the cache's cap of 12 m/s (trackviz/kinematics.py:77),
# and the logistic's slope is 1.01 per second at most, so 2e-15 holds for frames not sampled.
TOLERANCE = {"value": 2e-15, "strength": 2e-15}


def static(layer: Layer, match: Match) -> dict:
    """The layer's numbers. The port draws it as the page builds it: every attacker a target, the
    pressure on each, causal velocities and the ball merged into the carrier."""
    if not (layer.targets == "all" and layer.total and layer.causal and layer.ball):
        raise ValueError("the port draws pressing_intensity for every attacker, with the pressure, "
                         "causal velocities and the ball")
    defaults = inspect.signature(pressing.chances).parameters
    return {"floor": float(layer.floor), "speed_threshold": layer.speed_threshold,
            "within_s": layer.within_s,
            **{k: defaults[k].default for k in ("reaction_s", "max_speed", "sigma")}}


def inputs(ctx: Context, order: Sequence[int]) -> dict:
    """The ball's velocity on the real frame, (3,) in m/s, None where the layer leaves the ball
    out."""
    v = pressing.ball_velocity(ctx)
    return {"ball_velocity": None if v is None else v.tolist()}
