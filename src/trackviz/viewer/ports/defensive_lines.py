"""What the defensive lines' port reads once per match: the lines drawn, by the provider's names,
off the layer the page builds (`trackviz.block.DefensiveLines`)."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...block import DefensiveLines
    from ...io import Match

# A line holds its players' own positions, so the port and the layer meet to the bit.
TOLERANCE = {"xy": 1e-9}


def static(layer: DefensiveLines, match: Match) -> dict:
    """The lines the layer draws, as built."""
    return {"lines": list(layer.lines)}
