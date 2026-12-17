"""What the page's port of cover_shadow reads once per match: the DAS set of `accessible_space.py`,
the area of each point of the polar grid as integrate_surfaces weighs it (core.py:629-657), float32
as numpy computes it, and V(x)'s coefficients (`trackviz.xg`), the layer's own or those fitted on
the data present.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ... import xg
from .accessible_space import F32, angles, das, simulation

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

TOLERANCE = {
    # square metres: each shadow is a difference of two DAS, float64 sums over every point of the
    # polar grid of a field that carries numpy's float32 exp ulps, which do not average out; with
    # the library's exp rounded the two meet to float64 noise
    # (docs/prototypes/viewer3d/check_ports.py)
    "value": 5e-5,
}


def static(layer: Layer, match: Match) -> dict:
    """The DAS set on `match`, dr (T) and dA (PHI * T) of each grid point, and V(x)'s coefficients
    and posts. The port rings the layer as the page builds it, the DAS shadow, for the team in
    possession, on causal velocities."""
    if not layer.dangerous or layer.team is not None or not layer.causal or layer.xg is not None:
        raise ValueError("the port draws cover_shadow on its defaults bar n_angles and coef")
    kw = das(layer.n_angles)
    sim, phi = simulation(kw, match), angles(kw)
    r = np.asarray(sim["D"], F32)
    mid_r, mid_phi = (r[:-1] + r[1:]) / 2, (phi[:-1] + phi[1:]) / 2
    lo_r, hi_r = np.r_[r[:1], mid_r], np.r_[mid_r, r[-1:]]
    dphi = np.r_[mid_phi, phi[-1:]] - np.r_[phi[:1], mid_phi]
    da = (dphi[:, None] / (2 * np.pi) * (np.pi * hi_r[None, :] ** 2)
          - dphi[:, None] / (2 * np.pi) * (np.pi * lo_r[None, :] ** 2))
    coef = xg.fit() if layer.coef is None else np.asarray(layer.coef, float)
    return {"sim": sim, "dr": (hi_r - lo_r).tolist(), "dA": da.ravel().tolist(),
            "coef": [float(c) for c in coef], "post_y": xg.POST_Y}
