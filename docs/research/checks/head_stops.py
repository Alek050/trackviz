"""Whether the head's stop points hold up on the 25 fps body pose, before a view of a pass reads the
field of view at them. Aksum et al. 2021 find a scan's stop point, the last frame before the head
turns back, the part of it that holds the most players in view; on this pose the head's fast turns
follow the receiver's running speed and no scan threshold reproduces Jordet et al. 2020's order by
position (`scan_thresholds.py`), and the stops are read off the same head angle.

A stop is a stretch of at least STOP_S over which the head angle, low-passed as Kokubu et al. 2026
filter it, turns slower than a threshold, counted where the stretch begins. STOP_S is Aksum et al.
2020's mean fixation in 11 v 11, 242 ms; no source gives the threshold, so three are read. The
frame is `scan_thresholds.py`'s: the ten seconds before each outfield reception with the receiver's
head resolved on every pose frame, his role from the sheet and his mean speed from the cache.

The rule, fixed before the pose was read. At each threshold the stops follow running speed when
the 95% interval of the fastest third's mean rate less the slowest third's, players resampled with
their windows, leaves out zero, whichever the sign: a stop that comes with running, or that running
takes away, reads the run and not the look. The stops hold up only where they follow it at no
threshold. The verdict is printed from that measure.

Run: python docs/research/checks/head_stops.py
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from scipy.signal import butter, filtfilt
from scipy.stats import spearmanr

from scan_thresholds import ROLE, ROLES, SCAN_CUTOFF_HZ, WINDOW
from trackviz import cache, pose
from trackviz.io import skillcorner as sc
from trackviz.kinematics import run_starts

THRESHOLDS = (30.0, 60.0, 90.0)
STOP_S = 0.24
RESAMPLES, SEED = 2000, 0


def stops(head: ArrayLike, fps: float, threshold_deg_s: float) -> np.ndarray:
    """(S, 2) the stops in one unbroken run of head angles, in radians at `fps`: the index where
    each begins and the one after it ends. The angle is unwrapped, low-passed by a second-order
    Butterworth at SCAN_CUTOFF_HZ run both ways and differentiated, and a stop is every stretch of
    at least STOP_S with the angular speed under the threshold. A run too short for the filter has
    none."""
    a = np.unwrap(np.asarray(head, float))
    b, c = butter(2, SCAN_CUTOFF_HZ, fs=fps)
    if len(a) <= 3 * max(len(b), len(c)):
        return np.empty((0, 2), dtype=int)
    still = np.abs(np.degrees(np.gradient(filtfilt(b, c, a))) * fps) < threshold_deg_s
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0])).reshape(-1, 2)
    return edges[edges[:, 1] - edges[:, 0] >= round(STOP_S * fps)]


def check_detector() -> None:
    """The detector's cases, before it reads the pose: a head held, turned 90 degrees in 0.6 s,
    held and turned back is three stops at every threshold, and two holds shorter than STOP_S
    either side of a turn are none; a sway of 30 degrees at a stride's rate, 1.5 Hz, is none, as
    a run's head should be; a held head jittering by a degree is one stop, also across the wrap at
    pi; and a run too short for the filter has none."""
    fps, t = 25.0, np.arange(0, 6, 1 / 25)
    ramp = np.clip((t - 2.0) / 0.6, 0, 1) - np.clip((t - 3.6) / 0.6, 0, 1)
    held = np.radians(90.0) * 0.5 * (1 - np.cos(np.pi * ramp))
    assert [len(stops(held, fps, th)) for th in THRESHOLDS] == [3, 3, 3]
    short = np.radians(90.0) * np.clip((np.arange(0, 0.8, 1 / fps) - 0.1) / 0.6, 0, 1)
    assert len(stops(short, fps, 60.0)) == 0
    assert len(stops(np.radians(30.0) * np.sin(2 * np.pi * 1.5 * t), fps, 90.0)) == 0
    jitter = np.radians(1.0) * np.random.default_rng(SEED).standard_normal(len(t))
    assert len(stops(jitter, fps, 30.0)) == 1
    wrapped = np.arctan2(np.sin(np.pi + jitter), np.cos(np.pi + jitter))
    assert len(stops(wrapped, fps, 30.0)) == 1 and len(stops(wrapped[:6], fps, 30.0)) == 0


def per_match(mid: int) -> dict:
    """One match: the stop rate at each threshold before each outfield reception, with the
    receiver's role, speed and player, and the share of the window his head is stopped."""
    a = pose.load_angles(mid).sort_values(["player_id", "pose_frame_id"])
    frame, player = a.pose_frame_id.to_numpy(), a.player_id.to_numpy()
    head = a.head_angle.to_numpy()
    starts = run_starts(frame, player)
    ends = np.r_[starts[1:], len(a)]
    begins = {t: np.zeros(len(a), bool) for t in THRESHOLDS}
    held = {t: np.zeros(len(a), bool) for t in THRESHOLDS}
    for i, j in zip(starts, ends):
        for t in THRESHOLDS:
            for s, e in stops(head[i:j], pose.POSE_FPS, t):
                begins[t][i + s] = True
                held[t][i + s:i + e] = True
    run_of = np.repeat(np.arange(len(starts)), ends - starts)

    roster = sc.read_match(mid).roster.set_index("player_id")
    assert set(roster.position) <= set(ROLE) | {"GK", "SUB"}, "a position with no role"
    ev = sc.read_events(mid, columns=["event_type", "player_id", "frame_start"])
    rec = ev[ev.event_type == "player_possession"].dropna()
    rec = rec[roster.position.reindex(rec.player_id).to_numpy() != "GK"]
    row = pd.Series(np.arange(len(a)), index=pd.MultiIndex.from_arrays([player, frame]))
    moving = cache.load(mid, columns=["frame_id", "player_id", "vx", "vy"])
    speed = pd.Series(np.hypot(moving.vx, moving.vy).to_numpy(),
                      index=pd.MultiIndex.from_arrays([moving.player_id, moving.frame_id]))
    back = int(10 * sc.FPS)
    out = {"rate": {t: [] for t in THRESHOLDS}, "share": {t: [] for t in THRESHOLDS},
           "roles": [], "pace": [], "who": []}
    for p, f in zip(rec.player_id.astype(int), rec.frame_start.astype(int)):
        end = int(pose.pose_frame(f))
        span = row.reindex(pd.MultiIndex.from_arrays([np.full(WINDOW, p),
                                                      np.arange(end - WINDOW, end)]))
        if span.isna().any() or len(set(run_of[span.to_numpy(int)])) != 1:
            continue
        rows = span.to_numpy(int)
        for t in THRESHOLDS:
            out["rate"][t].append(begins[t][rows].sum() / 10.0)
            out["share"][t].append(held[t][rows].mean())
        out["roles"].append(ROLE.get(roster.position[p], -1))
        out["pace"].append(np.nanmean(speed.reindex(pd.MultiIndex.from_arrays(
            [np.full(back, p), np.arange(f - back, f)])).to_numpy()))
        out["who"].append(f"{mid}:{p}")
    out["receptions"] = len(rec)
    return out


def fast_less_slow(rate: np.ndarray, band: np.ndarray, who: np.ndarray) -> tuple[float, float,
                                                                                  float]:
    """The fastest third's mean rate less the slowest third's, and its 95% interval over RESAMPLES
    resamples of players, each with all his windows."""
    players = np.unique(who)
    rows = [np.flatnonzero(who == p) for p in players]
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(RESAMPLES):
        take = np.concatenate([rows[i] for i in rng.integers(0, len(players), len(players))])
        r, b = rate[take], band[take]
        if (b == 0).any() and (b == 2).any():
            gaps.append(r[b == 2].mean() - r[b == 0].mean())
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return rate[band == 2].mean() - rate[band == 0].mean(), lo, hi


if __name__ == "__main__":
    t0 = time.perf_counter()
    check_detector()
    got = Parallel(n_jobs=len(pose.matches()))(delayed(per_match)(m) for m in pose.matches())
    rate = {t: np.concatenate([g["rate"][t] for g in got]) for t in THRESHOLDS}
    share = {t: np.concatenate([g["share"][t] for g in got]) for t in THRESHOLDS}
    role = np.concatenate([g["roles"] for g in got])
    pace = np.concatenate([g["pace"] for g in got])
    who = np.concatenate([g["who"] for g in got])
    assert not np.isnan(pace).any(), "a window with no tracked speed"
    print(f"{sum(g['receptions'] for g in got)} outfield receptions, {len(pace)} with the head "
          f"resolved through the ten seconds before, of {len(np.unique(who))} players; a stop "
          f"lasts {STOP_S:.2f} s or more\n")
    head = " | ".join(f"{t:.0f} deg/s" for t in THRESHOLDS)

    def cells(m: np.ndarray) -> str:
        return " | ".join(f"{rate[t][m].mean():.2f} ± {rate[t][m].std():.2f} "
                          f"({share[t][m].mean():.0%})" for t in THRESHOLDS)

    print("Stops a second before a reception, mean ± sd, and in brackets the share of the window "
          "the head is stopped\n")
    print(f"| windows | {head} |\n|---|" + "---|" * len(THRESHOLDS))
    print(f"| all {len(pace)} | {cells(np.ones(len(pace), bool))} |")
    print(f"\n| role | windows | receiver's mean speed | {head} |")
    print("|---|---|---|" + "---|" * len(THRESHOLDS))
    for k, name in enumerate(ROLES):
        m = role == k
        print(f"| {name} | {m.sum()} | {pace[m].mean():.1f} m/s | {cells(m)} |")
    edges = np.percentile(pace, [100 / 3, 200 / 3])
    band = np.digitize(pace, edges)
    print(f"\n| receiver's mean speed, by third | windows | {head} |")
    print("|---|---|" + "---|" * len(THRESHOLDS))
    for k, (lo, hi) in enumerate(zip(np.r_[pace.min(), edges], np.r_[edges, pace.max()])):
        print(f"| {lo:.1f}-{hi:.1f} m/s | {(band == k).sum()} | {cells(band == k)} |")

    print()
    follows = []
    for t in THRESHOLDS:
        gap, lo, hi = fast_less_slow(rate[t], band, who)
        rho = spearmanr(pace, rate[t]).statistic
        follows.append(lo > 0 or hi < 0)
        print(f"at {t:.0f} deg/s: the fastest third less the slowest {gap:+.3f} stops/s, 95% "
              f"[{lo:+.3f}, {hi:+.3f}] over {RESAMPLES} resamples of players; Spearman with the "
              f"speed {rho:+.3f}; {'follows' if follows[-1] else 'does not follow'} running speed")
    print(f"\nVerdict: the stops {'do not hold up' if any(follows) else 'hold up'} on this pose "
          f"({sum(follows)} of {len(THRESHOLDS)} thresholds follow running speed).\n"
          f"{time.perf_counter() - t0:.1f} s")
