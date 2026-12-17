"""What the line breaks' port reads once per match: the lines drawn and whether each option's
player gets his words, off the layer the page builds, the provider's order of its lines and their
words (`trackviz.block`), and the filters of the written rule as `trackviz.recompute.line_break`
takes them by default, which is how the layer calls it on a moved frame."""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from ... import block, recompute

if TYPE_CHECKING:
    from ...block import PassLines
    from ...io import Match

# The lines, the paths and the crossings are positions, or a point on a segment between two found
# by the same divisions in the same order, so the port and the layer meet to float noise.
TOLERANCE = {"xy": 1e-9}


def static(layer: PassLines, match: Match) -> dict:
    """The layer's options as built, and the rule's filters and words."""
    rule = inspect.signature(recompute.line_break).parameters
    return {"lines": list(layer.lines), "words": layer.words, "order": list(recompute.LINES),
            "line_words": dict(block.LINE_WORDS),
            "forward": rule["around_within_deg"].default, "gap": rule["through_gap_m"].default,
            "min_pass": rule["min_pass_m"].default}
