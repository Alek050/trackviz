"""What the page's port of passing_options reads once per match: xC's parameter set as
`trackviz.accessible_space.completion` calls get_expected_pass_completion, its defaults with the
package's own (`trackviz.accessible_space.XC`) and the passer out of the race, on the match's pitch
(`accessible_space.py`), and the width every lane takes on a moved frame
(`trackviz.passing_options.MOVED_VALUE`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ... import accessible_space as space
from ...passing_options import MOVED_VALUE
from .accessible_space import parameters, simulation

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

TOLERANCE = {
    # MOVED_VALUE, the same constant on every lane
    "value": 0.0,
    # xC: numpy's float32 cos and sin of the pass's angle miss the correctly rounded values the port
    # takes on part of the angles, and an ulp of the direction moves the ray's far points, which the
    # steep rate turns into a few millionths of xC; with the library's cos, sin and exp rounded the
    # two meet (docs/prototypes/viewer3d/check_ports.py)
    "strength": 1e-5,
}


def static(layer: Layer, match: Match) -> dict:
    """xC's set on `match` and the moved lane's width. The port draws the layer as the page builds
    it, the safest option edged, on causal velocities."""
    from accessible_space import get_expected_pass_completion
    if not layer.edges or not layer.causal:
        raise ValueError("the port draws passing_options with edges and causal velocities")
    kw = parameters(get_expected_pass_completion, exclude_passer=True) | space.XC
    if not (kw["use_poss"] and kw["use_fixed_v0"] and kw["clip_to_pitch"]) or kw["respect_offside"]:
        raise ValueError("the port follows xC with use_poss, use_fixed_v0 and clip_to_pitch True "
                         "and no offside")
    return {"sim": simulation(kw, match), "moved_value": MOVED_VALUE}
