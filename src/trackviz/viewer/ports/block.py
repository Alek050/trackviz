"""What the block's port reads once per match: whether the goalkeeper is in the shape and the
extents drawn, off the layer the page builds, and where the dimension lines and their words sit
(`trackviz.block`)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ... import block

if TYPE_CHECKING:
    from ...block import Block
    from ...io import Match

# The hull's vertices and the extents' ends are positions themselves, and the dimension lines a
# sum or a difference of them, so the port and the layer meet to the bit.
TOLERANCE = {"xy": 1e-9}


def static(layer: Block, match: Match) -> dict:
    """The layer's options as built and the block's measures in the margin."""
    return {"keeper": layer.keeper, "extents": layer.extents, "extent": block.EXTENT_M,
            "tick": block.TICK_M, "words": block.WORDS_M}
