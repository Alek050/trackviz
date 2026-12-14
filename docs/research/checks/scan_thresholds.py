"""Kokubu et al. 2026's scan detector on the head angle of the 25 fps body pose, at the four
thresholds they tested. The detector lives here, with its cases, and not in the package: on this
pose no threshold is known to count scans.

Kokubu et al. counted scans on a head IMU at 200 Hz in a 6-a-side game and found 250 deg/s the
threshold whose counts matched two coaches' video counts best (concordance 0.932, F1 0.753), with a
scan's peak angular velocity at 404 ± 51 deg/s there; 125 deg/s, the laboratory threshold the
earlier IMU work used, nearly doubled the count. Here the angle comes from the nose and ears of the
provider's pose, not from a sensor, at an eighth of the rate. What is measured, per threshold:
scans per second over the ten seconds before a player receives the ball, Jordet et al. 2020's
window, where they counted 0.44 ± 0.30 scans/s on video in the Premier League, in all, by their
five roles and by the receiver's mean speed over the window; scans per minute over all the time the
head is resolved; and, at 250 deg/s, the peak angular velocity of each scan.

A window counts only when the receiver's head is resolved on every pose frame of it, and the
detector runs on the whole unbroken run around it. Receptions are the starts of outfield players'
possessions, roles come from the sheet's starting positions, and speeds from the cache.

Run: python docs/research/checks/scan_thresholds.py
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from scipy.signal import butter, filtfilt

from trackviz import cache, orientation, pose
from trackviz.io import skillcorner as sc
from trackviz.kinematics import run_starts

THRESHOLDS = (125.0, 200.0, 250.0, 300.0)
KOKUBU_DEG_S = 250.0
# Kokubu et al. 2026's detector (Front. Psychol. 17:1785026): their filter and pairing window
SCAN_WINDOW_S, SCAN_CUTOFF_HZ = 1.0, 5.0
WINDOW = int(10 * pose.POSE_FPS)
# Jordet et al. 2020's five roles, in their order, from the sheet's starting positions. A
# substitute's sheet position is SUB: its windows count in the totals, not by role.
ROLES = ("central defender", "side defender", "central midfielder", "winger", "forward")
ROLE = {"LCB": 0, "RCB": 0, "CB": 0, "LB": 1, "RB": 1, "LWB": 1, "RWB": 1, "LDM": 2, "RDM": 2,
        "DM": 2, "CM": 2, "AM": 2, "LW": 3, "RW": 3, "LM": 3, "RM": 3, "CF": 4}


def scans(head: ArrayLike, fps: float, threshold_deg_s: float) -> np.ndarray:
    """Kokubu et al. 2026's scans in one unbroken run of head angles, in radians at `fps`: the index
    where each begins.

    The angle is unwrapped, low-passed by a second-order Butterworth at SCAN_CUTOFF_HZ run both
    ways, and differentiated. A scan is the angular velocity passing the threshold one way and
    then the other within SCAN_WINDOW_S, the pair counted once: a turn away and back, whatever the
    ball does. A run too short for the filter has none. Zero-phase, so not a model feature.

    The threshold belongs to the signal and has no default. On a head IMU at 200 Hz, 250 deg/s
    matched coaches' video counts in a 6-on-6 small-sided game, and the laboratory's 125 deg/s
    nearly doubled them (Kokubu et al.). On the 25 fps pose, every threshold from 125 to 300 deg/s
    counts more the faster the player runs, and none reproduces the published pattern by position
    (the tables this script prints).
    """
    a = np.unwrap(np.asarray(head, float))
    b, c = butter(2, SCAN_CUTOFF_HZ, fs=fps)
    if len(a) <= 3 * max(len(b), len(c)):
        return np.empty(0, dtype=int)
    w = np.degrees(np.gradient(filtfilt(b, c, a))) * fps    # radians per sample to degrees per s
    fast = np.abs(w) > threshold_deg_s
    first = np.flatnonzero(fast & ~np.r_[False, fast[:-1]])
    turn = np.sign(w[first])
    found, k = [], 0
    while k < len(first) - 1:
        if turn[k + 1] != turn[k] and first[k + 1] - first[k] <= SCAN_WINDOW_S * fps:
            found.append(first[k])
            k += 2                    # away and back is one scan: both crossings are used
        else:
            k += 1
    return np.asarray(found, dtype=int)


def _turn(peak_deg: float, seconds: float, fps: float = 25.0, total_s: float = 6.0,
          start_s: float = 2.0) -> np.ndarray:
    """A head held still, turned `peak_deg` away and back over `seconds` as one raised cosine."""
    t = np.arange(0, total_s, 1 / fps)
    phase = np.clip((t - start_s) / seconds, 0, 1)
    return np.radians(peak_deg * 0.5 * (1 - np.cos(2 * np.pi * phase)))


def check_detector() -> None:
    """The detector's cases, before it reads the pose: 90 degrees away and back in 0.6 s peaks near
    470 deg/s, the scale Kokubu et al. report, and is one scan at 125 and 250 deg/s and none at
    1000; a turn that stays and a slow sway are none, the sway also when it crosses the wrap at pi
    every 0.75 s, which an angle left wrapped would count; one through the wrap still counts; and
    a run too short for the filter has none."""
    head = _turn(90.0, 0.6)
    assert [len(scans(head, 25.0, t)) for t in (125.0, 250.0, 1000.0)] == [1, 1, 0]
    t = np.arange(0, 6, 1 / 25)
    assert len(scans(np.radians(90.0) * np.clip(t - 2.0, 0, 0.3) / 0.3, 25.0, 125.0)) == 0
    assert len(scans(np.radians(30.0) * np.sin(2 * np.pi * t / 4), 25.0, 125.0)) == 0
    across = orientation.wrap(np.pi + np.radians(10.0) * np.sin(2 * np.pi * t / 1.5))
    assert len(scans(across, 25.0, 125.0)) == 0
    wrapped = orientation.wrap(np.pi - 0.2 + _turn(90.0, 0.6))
    assert len(scans(wrapped, 25.0, 125.0)) == 1 and len(scans(wrapped[:6], 25.0, 125.0)) == 0


def per_match(mid: int) -> dict:
    """One match: the scan rate at each threshold before each outfield reception, with the
    receiver's role and speed, the scan peaks, and the scans per resolved minute."""
    a = pose.load_angles(mid).sort_values(["player_id", "pose_frame_id"])
    frame, player = a.pose_frame_id.to_numpy(), a.player_id.to_numpy()
    head = a.head_angle.to_numpy()
    starts = run_starts(frame, player)
    b, c = butter(2, SCAN_CUTOFF_HZ, fs=pose.POSE_FPS)
    found = {t: [] for t in THRESHOLDS}
    peaks, run_of = [], np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(a)]))
    for i, j in zip(starts, np.r_[starts[1:], len(a)]):
        for t in THRESHOLDS:
            found[t].append(i + scans(head[i:j], pose.POSE_FPS, t))
        # filtfilt pads by 3 x the 3 coefficients of butter(2) and needs more samples than that
        if j - i > 9:
            w = np.abs(np.degrees(np.gradient(filtfilt(b, c, np.unwrap(head[i:j])))))
            w *= pose.POSE_FPS
            for k in scans(head[i:j], pose.POSE_FPS, KOKUBU_DEG_S):
                peaks.append(w[k:k + int(SCAN_WINDOW_S * pose.POSE_FPS)].max())
    is_scan = {t: np.zeros(len(a), bool) for t in THRESHOLDS}
    for t in THRESHOLDS:
        is_scan[t][np.concatenate(found[t])] = True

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
    rates, roles, pace = {t: [] for t in THRESHOLDS}, [], []
    for p, f in zip(rec.player_id.astype(int), rec.frame_start.astype(int)):
        end = int(pose.pose_frame(f))
        span = row.reindex(pd.MultiIndex.from_arrays([np.full(WINDOW, p),
                                                      np.arange(end - WINDOW, end)]))
        if span.isna().any() or len(set(run_of[span.to_numpy(int)])) != 1:
            continue
        for t in THRESHOLDS:
            rates[t].append(is_scan[t][span.to_numpy(int)].sum() / 10.0)
        roles.append(ROLE.get(roster.position[p], -1))
        pace.append(np.nanmean(speed.reindex(pd.MultiIndex.from_arrays(
            [np.full(back, p), np.arange(f - back, f)])).to_numpy()))
    minutes = len(a) / pose.POSE_FPS / 60
    return {"windows": rates, "roles": roles, "pace": pace, "peaks": peaks, "minutes": minutes,
            "per_minute": {t: is_scan[t].sum() / minutes for t in THRESHOLDS},
            "receptions": len(rec)}


if __name__ == "__main__":
    t0 = time.perf_counter()
    check_detector()
    got = Parallel(n_jobs=len(pose.matches()))(delayed(per_match)(m) for m in pose.matches())
    n = sum(len(g["windows"][THRESHOLDS[0]]) for g in got)
    print(f"{sum(g['receptions'] for g in got)} outfield receptions, {n} with the head resolved "
          f"through the ten seconds before; {sum(g['minutes'] for g in got):.0f} player-minutes of "
          "resolved head in all\n")
    rate = {t: np.concatenate([g["windows"][t] for g in got]) for t in THRESHOLDS}
    role = np.concatenate([g["roles"] for g in got])
    pace = np.concatenate([g["pace"] for g in got])
    assert not np.isnan(pace).any(), "a window with no tracked speed"
    minutes = sum(g["minutes"] for g in got)
    print("| threshold | scans/s before a reception | scans per resolved minute |\n|---|---|---|")
    for t in THRESHOLDS:
        per_min = sum(g["per_minute"][t] * g["minutes"] for g in got) / minutes
        print(f"| {t:.0f} deg/s | {rate[t].mean():.2f} ± {rate[t].std():.2f} | {per_min:.1f} |")

    def cells(m: np.ndarray) -> str:
        return " | ".join(f"{rate[t][m].mean():.2f} ± {rate[t][m].std():.2f}" for t in THRESHOLDS)

    head = " | ".join(f"{t:.0f} deg/s" for t in THRESHOLDS)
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
    peaks = np.concatenate([g["peaks"] for g in got])
    print(f"\nAt {KOKUBU_DEG_S:.0f} deg/s, {len(peaks)} scans peak at "
          f"{peaks.mean():.0f} ± {peaks.std():.0f} deg/s (Kokubu et al.: 404 ± 51). "
          f"Jordet et al. 2020: 0.44 ± 0.30 scans/s.\n{time.perf_counter() - t0:.1f} s")
