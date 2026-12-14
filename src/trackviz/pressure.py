"""Arrival times, whose minimum over the opponents is the pressure on the ball carrier (Narizuka,
Sakamoto, Yamamoto & Yamazaki 2026, arXiv:2606.09452).

Each player moves under the Fujimura-Sugihara model, m x'' = F n - k x', with the direction n free
(Fujimura & Sugihara 2005). The places a player can reach t seconds from now then form a disc,
centred at x0 + v0 (1 - e^(-a t)) / a with radius Vmax (t - (1 - e^(-a t)) / a), a = k / m, with a
in 1/s and Vmax in m/s. A player's arrival time at a point is the first t whose disc holds it.
`arrival_times` gives those times, and the pressure on the carrier is their minimum over the
opponents, the time the fastest of them needs to reach the carrier's spot, which
docs/research/checks/arrival_pressure.py computes over every possession. The kinetic parameters
are the ones the authors validated on sprints in tracking data (Narizuka, Takizawa & Yamazaki
2023, Sci. Rep. 13, 865) and use in the paper.

`ArrivalPressure` is that minimum as a layer, one value per frame drawn on the timeline: none
while nobody holds the ball. Nothing here is learnt, so it recomputes on a frame where a player
has been moved. Velocities for anything scored against outcomes are the causal ones
(`trackviz.kinematics`), and the layer reads them where the frame carries them.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from . import events
from .layers import Context, Layer, PerFrame, register

ALPHA, VMAX = 1.0, 10.0
HORIZON_S = 10.0
# the timeline's far end, set by eye: even the provider's lowest pressure level has its median
# arrival time under it (docs/research/checks/arrival_pressure.py)
AXIS_S = 2.5
# halvings of a bracket inside [0, 1 / alpha], to float64's resolution
BISECTIONS = 52


def arrival_times(xy: ArrayLike, v: ArrayLike, target: ArrayLike, alpha: float = ALPHA,
                  vmax: float = VMAX) -> np.ndarray:
    """The first time each player's reachable disc holds `target`.

    xy and v are positions in metres and velocities in m/s, (..., n, 2); target is (..., 2), one
    point per leading index. Returns (..., n) seconds, 0 for a player already there and NaN past
    HORIZON_S.

    Solved exactly in p = (1 - e^(-alpha t)) / alpha, along which the disc's centre runs straight.
    The gap, the centre's distance to the target less the radius, falls until the centre passes
    closest to the target, at p0; past it the gap's slope is concave, the distance's slope being
    concave and the radius's convex, so the gap falls, may rise between p1 and p2, and falls again.
    The first arrival is the gap's one root on [0, p1] or, failing that, on [p2, end], each found
    by bisection: a player who runs through the target, inside the disc for a millisecond or two,
    arrives at the first touch.
    """
    xy, v, target = (np.asarray(a, float) for a in (xy, v, target))
    q = target[..., None, :] - xy                                              # (..., n, 2)
    qq, qv, s2 = (q * q).sum(-1), (q * v).sum(-1), (v * v).sum(-1)
    zero, end = np.zeros(s2.shape), np.full(s2.shape, (1.0 - np.exp(-alpha * HORIZON_S)) / alpha)

    def gap(p: np.ndarray, order: int = 0) -> np.ndarray:
        """The gap at p, or its first or second derivative in p."""
        dist = np.sqrt(np.maximum(qq - 2 * p * qv + p * p * s2, 0.0))
        if order == 0:
            return dist - vmax * (-np.log1p(-alpha * p) / alpha - p)
        slope = (p * s2 - qv) / dist
        if order == 1:
            return slope - vmax * alpha * p / (1 - alpha * p)
        return (s2 - slope ** 2) / dist - vmax * alpha / (1 - alpha * p) ** 2

    with np.errstate(invalid="ignore", divide="ignore"):
        p0 = np.clip(np.where(s2 > 0, qv / s2, 0.0), 0.0, end)
        peak = np.where(gap(p0, 2) <= 0, p0, np.where(gap(end, 2) >= 0, end,
                                                       _bisect(lambda p: gap(p, 2) <= 0, p0, end)))
        rises = gap(peak, 1) > 0
        p1 = np.where(~rises, end, np.where(gap(p0, 1) > 0, p0,
                                            _bisect(lambda p: gap(p, 1) > 0, p0, peak)))
        p2 = np.where(~rises | (gap(end, 1) >= 0), end,
                      _bisect(lambda p: gap(p, 1) <= 0, peak, end))
        early = gap(p1) <= 0
        a, b = np.where(early, zero, p2), np.where(early, p1, end)
        t = -np.log1p(-alpha * _bisect(lambda p: gap(p) <= 0, a, b)) / alpha
        return np.where(gap(zero) <= 0, 0.0, np.where(gap(b) <= 0, t, np.nan))


def _bisect(turns: Callable[[np.ndarray], np.ndarray], a: np.ndarray,
            b: np.ndarray) -> np.ndarray:
    """Where `turns` becomes true in [a, b], for one false at a and true at b."""
    for _ in range(BISECTIONS):
        mid = (a + b) / 2
        yes = turns(mid)
        a, b = np.where(yes, a, mid), np.where(yes, mid, b)
    return b


def on_carrier(ctx: Context) -> float:
    """The opponents' minimum arrival time at the carrier's spot on the context's frame, from the
    causal velocities where the frame carries them; NaN with nobody on the ball, past HORIZON_S or
    with a velocity missing."""
    c = events.carrier(ctx.events)
    p = ctx.players
    if c is None or c not in p["player_id"].to_numpy():
        return float("nan")
    me = p[p["player_id"] == c].iloc[0]
    opp = p[p["team"] != me["team"]]
    cols = ["vx_causal", "vy_causal"] if "vx_causal" in p else ["vx", "vy"]
    if not set(cols) <= set(p):
        return float("nan")
    v = opp[cols].to_numpy(float)
    if np.isnan(v).any():
        return float("nan")
    times = arrival_times(opp[["x", "y"]].to_numpy(float), v, me[["x", "y"]].to_numpy(float))
    return float(np.nanmin(times)) if np.isfinite(times).any() else float("nan")


@register
class ArrivalPressure(Layer):
    """The pressure on the player on the ball, frame by frame: how soon the fastest opponent can
    reach the carrier's spot (`on_carrier`), drawn on the timeline with 0 s on top, so the curve
    rises as the pressure does; nothing while nobody holds the ball."""

    name = "arrival_pressure"
    citation = ("Narizuka, Sakamoto, Yamamoto & Yamazaki (2026), arXiv:2606.09452, on the "
                "Fujimura-Sugihara motion model")
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_pressure.py::test_a_player_at_rest_arrives_when_the_model_says",
        "tests/test_pressure.py::"
        "test_the_first_entry_matches_a_fine_scan_past_the_closest_approach",
    )

    def credit(self) -> str:
        return "Pressure on the ball by the opponents' arrival time"

    def title(self, ctx: Context) -> str:
        return "Pressure on the ball"

    def compute(self, ctx: Context) -> PerFrame:
        return PerFrame(value=on_carrier(ctx), vmax=AXIS_S, rising=False, unit="s",
                        style="pressure", heading="Pressure on the ball")
