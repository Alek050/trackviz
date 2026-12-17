"""What the last line's port reads once per match: where the line comes from and whether its
height is written, off the layer the page builds, and where its words sit (`trackviz.block`)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ... import block

if TYPE_CHECKING:
    from ...block import LastLine
    from ...io import Match

# The line stands on a player's own x, turned twice by a sign, so the port and the layer meet to
# the bit.
TOLERANCE = {"xy": 1e-9}


def static(layer: LastLine, match: Match) -> dict:
    """The layer's options as built and the height of its words over the touchline."""
    return {"source": layer.source, "height": layer.height, "words": block.WORDS_M}
