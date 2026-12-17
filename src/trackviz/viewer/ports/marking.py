"""What the marking port reads once per match: the layer's fitted weights of the attacker, the ball
and the goal, its spread, its floor, its lanes' width and the phases it draws in, off the layer the
page builds (`trackviz.viewer.layers.built`), which reads them from the refits where there are
some (`trackviz.marking.fitted`, `trackviz.refits`)."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...io import Match
    from ...marking import Marking

# The layer sums each defender's shares with numpy's pairwise sum and the port in a running one,
# so a certainty differs by a bit or so (docs/prototypes/viewer3d/check_ports.py); the floor is
# compared on the certainty itself, so a pair on one side alone shows as such, not within this.
TOLERANCE = {"value": 2e-15, "strength": 2e-15}


def static(layer: Marking, match: Match) -> dict:
    """The layer's own numbers, as built."""
    return {"gamma": [float(g) for g in layer.gamma], "sigma": float(layer.sigma),
            "floor": float(layer.floor), "width": layer.width,
            "phases": None if layer.phases is None else sorted(layer.phases)}
