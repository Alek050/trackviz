"""pressure.py: arrival times against the model solved by hand or scanned finely, and the shapes it
takes."""
import numpy as np
from scipy.optimize import brentq

from trackviz import pressure


def _gap(t, dist: float, speed: float):
    """The radius less the centre's distance, for a player running straight at a point `dist` m
    ahead at `speed` m/s."""
    drift = (1 - np.exp(-pressure.ALPHA * t)) / pressure.ALPHA
    return pressure.VMAX * (t - drift) - np.abs(dist - speed * drift)


def _scan(xy, v, target, step: float = 1e-5, until: float = 2.0) -> float:
    """The first time the disc holds the target, by brute force on a fine grid."""
    xy, v, target = (np.asarray(a, float) for a in (xy, v, target))
    t = np.arange(0.0, until, step)
    drift = (1 - np.exp(-pressure.ALPHA * t)) / pressure.ALPHA
    gap = pressure.VMAX * (t - drift) - np.linalg.norm(target - xy - np.outer(drift, v), axis=1)
    k = np.flatnonzero(gap >= 0)[0]
    return t[k] - step * gap[k] / (gap[k] - gap[k - 1])


def test_a_player_at_rest_arrives_when_the_model_says():
    """At rest the disc stays centred, so 5 m away is reached when its radius is 5 m."""
    exact = brentq(lambda t: _gap(t, 5.0, 0.0), 0.1, 5.0)
    got = pressure.arrival_times([[0.0, 0.0]], [[0.0, 0.0]], [5.0, 0.0])
    assert np.isclose(got[0], exact, atol=1e-6)


def test_running_through_the_spot_arrives_as_the_disc_first_touches_it():
    """5 m/s through a point 0.15 m ahead: the disc holds it for under 2 ms about 0.03 s in, and
    only grows over it again at 0.83 s."""
    closest = -np.log1p(-pressure.ALPHA * 0.15 / 5.0) / pressure.ALPHA
    exact = brentq(lambda t: _gap(t, 0.15, 5.0), 1e-9, closest)
    got = pressure.arrival_times([[0.0, 0.0]], [[5.0, 0.0]], [0.15, 0.0])
    assert np.isclose(got[0], exact, atol=1e-6)


def test_the_first_entry_matches_a_fine_scan_past_the_closest_approach():
    """A graze, held just after the centre passes closest, like the opponent at 2006363's frame
    18202 (0.85 m away, 7.17 m/s, cosine 0.996); a point behind the runner; one ahead of him."""
    off = np.arccos(0.996)
    cases = [([0.0, 0.0], [7.17, 0.0], [0.85 * np.cos(off), 0.85 * np.sin(off)]),
             ([0.0, 0.0], [5.0, 0.0], [-3.0, 1.0]), ([0.0, 0.0], [6.0, 2.0], [9.0, -2.0])]
    for xy, v, target in cases:
        got = pressure.arrival_times([xy], [v], target)[0]
        assert np.isclose(got, _scan(xy, v, target), atol=1e-4), (v, target, got)


def test_running_at_the_spot_arrives_sooner_and_running_away_later():
    xy = [[0.0, 0.0]] * 3
    v = [[0.0, 0.0], [6.0, 0.0], [-6.0, 0.0]]
    still, towards, away = pressure.arrival_times(xy, v, [5.0, 0.0])
    assert towards < still < away


def test_a_player_on_the_spot_takes_no_time_and_one_too_far_never_arrives():
    got = pressure.arrival_times([[3.0, 4.0], [300.0, 0.0]], [[0.0, 0.0]] * 2, [3.0, 4.0])
    assert got[0] == 0.0 and np.isnan(got[1])


def test_frames_and_players_broadcast_one_target_per_frame():
    xy = np.zeros((3, 2, 2))
    xy[:, 1, 0] = 10.0
    got = pressure.arrival_times(xy, np.zeros_like(xy), np.array([[1.0, 0], [5.0, 0], [9.0, 0]]))
    assert got.shape == (3, 2)
    assert got[0, 0] < got[0, 1] and np.isclose(got[1, 0], got[1, 1]) and got[2, 1] < got[2, 0]
