"""What the page's ports of accessible-space's layers read once per match
(`trackviz.viewer.ports`): a parameter set of the library as its own function defaults it, with
the grids along a ray that depend only on those parameters and the match's pitch, computed by numpy
as the library computes them (core.py:164-219, interface.py:709, 928-929), so the float32
arithmetic of _accessible_space.js starts from the library's own numbers; and, for
accessible_space, the cells of its Surface (`trackviz.accessible_space.grid`).
"""
from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Layer

TOLERANCE = {
    # numpy's float32 exp misses the correctly rounded value the port takes on part of its inputs,
    # and those ulps of the chance the ball is still loose reach the field linearly; with the
    # library's exp rounded the two meet to float64 noise (docs/prototypes/viewer3d/check_ports.py)
    "value": 2e-6,
}
F32 = np.float32
# what the port follows; another value of these is another code path of the library
FOLLOWED = ("use_float32", "use_approx_two_point", "use_efficient_sigmoid",
            "keep_inertial_velocity")


def parameters(fn: Callable, **given: object) -> dict:
    """The keywords `fn` runs with: its defaults, `given` over them."""
    return {k: p.default for k, p in inspect.signature(fn).parameters.items()
            if p.default is not p.empty} | given


def das(n_angles: int) -> dict:
    """DAS's keywords as `trackviz.accessible_space.space` calls get_dangerous_accessible_space."""
    from accessible_space import get_dangerous_accessible_space
    kw = parameters(get_dangerous_accessible_space, n_angles=n_angles)
    if kw["exclude_passer"] or not kw["respect_offside"]:
        raise ValueError("the port's DAS keeps the player on the ball in the race and applies "
                         "offside, as exclude_passer=False and respect_offside=True")
    if kw["pass_start_location_offset"] or kw["phi_offset"]:
        raise ValueError("the port's DAS starts every ray on the ball and its first direction at "
                         "0, as pass_start_location_offset and phi_offset of 0")
    return kw


def angles(kw: dict) -> np.ndarray:
    """The DAS directions, float32 (interface.py:928, core.py:167)."""
    return np.linspace(kw["phi_offset"], 2 * np.pi + kw["phi_offset"], kw["n_angles"],
                       endpoint=False).astype(F32)


def simulation(kw: dict, match: Match) -> dict:
    """The parameter set `kw` as _accessible_space.js reads it: each scalar as the float32 numpy
    turns it into beside a float32 array; the ball's distances D along a ray and its times Tb at
    each speed (V, T), the first step of those times DT, and the divisor of the rate at each speed;
    for DAS the directions' cosines and sines and the step along a ray."""
    from accessible_space.motion_models import constant_velocity_time_to_arrive_1d
    off = [k for k in FOLLOWED if not kw[k]]
    if off:
        raise ValueError(f"the port follows accessible-space with {', '.join(off)} True")
    half_l, half_w = match.pitch_length / 2, match.pitch_width / 2
    step, start = kw["radial_gridsize"], kw["pass_start_location_offset"]
    longest = np.sqrt((half_l - -half_l) ** 2 + (half_w - -half_w) ** 2) + step * 3
    d = np.arange(start, longest + start + step, step, dtype=F32)
    v0 = np.linspace(kw["v0_min"], kw["v0_max"], round(kw["n_v0"])).astype(F32)
    tb = constant_velocity_time_to_arrive_1d(x=d[0], v=v0[:, None], x_target=d[None, :])
    tb += kw["time_offset_ball"]
    scalars = {"R": step, "b0": kw["b0"], "b1": kw["b1"], "vel": kw["player_velocity"],
               "ti": kw["inertial_seconds"], "tol": kw["tol_distance"],
               "reach": kw["a_max"] * kw["inertial_seconds"], "vmax": kw["v_max"]}
    out = {k: float(F32(v)) for k, v in scalars.items()} | {
        "use_max": bool(kw["use_max"]), "normalize": bool(kw["normalize"]), "D": d.tolist(),
        "Tb": tb.ravel().tolist(), "DT": (tb[:, 1] - tb[:, 0]).tolist(),
        "div": (F32(kw["factor"]) * v0 ** -F32(kw["factor2"])).tolist()}
    if "n_angles" in kw:
        phi = angles(kw)
        out |= {"cos": np.cos(phi).tolist(), "sin": np.sin(phi).tolist(),
                "step": float(d[1] - d[0])}
    return out


def static(layer: Layer, match: Match) -> dict:
    """The DAS set on `match` and the Surface's cells, both pitch edges included. The port draws
    the layer as the page builds it, the field undangerous, for the team in possession, on causal
    velocities."""
    if layer.dangerous or layer.team is not None or not layer.causal or layer.xg is not None:
        raise ValueError("the port draws accessible_space on its defaults bar cell_m, n_angles "
                         "and coef")
    length, width, cell = match.pitch_length, match.pitch_width, layer.cell_m
    return {"sim": simulation(das(layer.n_angles), match),
            "x": np.linspace(-length / 2, length / 2, int(round(length / cell)) + 1).tolist(),
            "y": np.linspace(-width / 2, width / 2, int(round(width / cell)) + 1).tolist()}
