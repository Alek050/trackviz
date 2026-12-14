"""Where floodlight's arrival times land for a player running through a point, under both of its
motion models.

floodlight 1.2.0's DiscreteVoronoiModel takes the arrival time as the smallest t at which the
reachable disc holds the point, found by bisection between analytical bounds (`_bisect_roots`:
1e-2 s, 10 iterations, the bracket's top). A player who runs through the point has the disc hold
it, let it go and hold it again later, and the bisection can return the later entry, under
Fujimura and Sugihara's model (2005) and under Taki and Hasegawa's (2000) alike. Fujimura-Sugihara
is called as floodlight calls it, with trackviz.pressure's alpha and vmax, on the two cases of
tests/test_pressure.py that pin the first entry: a runner through a point 0.15 m ahead at 5 m/s,
and the graze of 2006363's frame 18202; its first entry is solved exactly before the closest
approach, from where a 0.001 s scan sees the disc start to hold the point. Taki-Hasegawa is called
with floodlight's own a_max on runners through points straight ahead, whose first entry has a
closed form: the point d ahead at speed s is first held when a t^2 / 2 + s t = d.

Run with floodlight installed, which no extra of the package carries:
python docs/research/checks/floodlight_arrival.py
"""
from types import SimpleNamespace

import floodlight
import numpy as np
from floodlight.models.space import DiscreteVoronoiModel
from scipy.optimize import brentq

from trackviz import pressure


def gap(t: float, xy: np.ndarray, v: np.ndarray, target: np.ndarray) -> float:
    """The disc's radius less its centre's distance to `target` at time t: >= 0 holds it."""
    drift = (1 - np.exp(-pressure.ALPHA * t)) / pressure.ALPHA
    return pressure.VMAX * (t - drift) - np.linalg.norm(target - xy - drift * v)


model = SimpleNamespace(_alpha=pressure.ALPHA, _vmax=pressure.VMAX)
off = np.arccos(0.996)
cases = {"through 0.15 m ahead at 5 m/s": ([0.0, 0.0], [5.0, 0.0], [0.15, 0.0]),
         "2006363 frame 18202's graze": ([0.0, 0.0], [7.17, 0.0],
                                         [0.85 * np.cos(off), 0.85 * np.sin(off)])}
print(f"floodlight {floodlight.__version__}, alpha {pressure.ALPHA}, vmax {pressure.VMAX}")
for name, (xy, v, target) in cases.items():
    xy, v, target = (np.asarray(a, float) for a in (xy, v, target))
    theirs = DiscreteVoronoiModel._fujimura_sugihara_arrival_time(
        model, target[None], xy[None], v[None], np.array([np.linalg.norm(v)]))[0, 0]
    t = np.arange(1e-9, 3.0, 1e-3)
    holds = np.array([gap(s, xy, v, target) for s in t]) >= 0
    starts = t[np.flatnonzero(np.diff(holds.astype(int)) == 1) + 1]
    first = brentq(gap, 1e-9, starts[0], args=(xy, v, target))
    print(f"{name}: floodlight {theirs:.4f} s; first entry {first:.6f} s "
          f"(trackviz.pressure {pressure.arrival_times([xy], [v], target)[0]:.6f} s); the disc "
          "starts to hold the point at " + ", ".join(f"{s:.3f}" for s in starts) + " s")

A_MAX = 4.2     # floodlight 1.2.0's default for Taki-Hasegawa (models/space.py:168)
taki = SimpleNamespace(_max_acceleration=A_MAX)
for d, s in ((0.15, 5.0), (1.0, 5.0), (2.5, 5.0), (3.5, 5.0), (5.0, 8.0)):
    xy, v, target = np.zeros(2), np.array([s, 0.0]), np.array([d, 0.0])
    theirs = DiscreteVoronoiModel._taki_hasegawa_arrival_time(
        taki, target[None], xy[None], v[None], np.array([s]))[0, 0]
    first = (-s + np.sqrt(s * s + 2 * A_MAX * d)) / A_MAX
    print(f"Taki-Hasegawa, {d} m ahead at {s} m/s: floodlight {theirs:.4f} s; first entry "
          f"{first:.4f} s")
