"""Which smoothing of the positions gives the velocity that is drawn: five families of smoother
against the body pose's mid-hip, a second measurement of the same player in the matches with pose.
Preregistered in smoothing.prereg.md, whose sha256 it prints as it runs.

The provider's positions arrive low-passed (`--look`), so a frame set apart is predicted from its
neighbours whatever the method and no measure here sets frames apart. The reference is the
mid-hip's own displacement at 25 fps, generated apart from the tracking: with its error independent
of the tracking's, a candidate's mean squared difference to it is the candidate's own error plus a
constant.

Each configuration smooths x and y apart inside a run, as `trackviz.kinematics` cuts its runs, and
is first run on four tracks of known velocity (`--known`). On the data, each family's
configuration is chosen on one pose match and scored on the other, both ways round, against the
filter the package draws, with a 95% interval over resampled players. The report prints its
verdict from that measure, and from how often the arrow would change across every match; its
output is smoothing.txt, the positions' own smoothing_look.txt and the head's, which is
exploratory, smoothing_head.txt, each a mode's standard output, the figure it names apart. The
Kalman smoother is pynumdiff's and One Euro its authors' OneEuroFilter, two installs the package
itself does not ask for.

Run: python docs/research/checks/smoothing.py --look PNG            the positions, no smoother
     python docs/research/checks/smoothing.py --known               the tracks of known velocity
     python docs/research/checks/smoothing.py --run OUT --jobs N    every configuration, saved
     python docs/research/checks/smoothing.py --report OUT --jobs N --figure PNG   the measure
     python docs/research/checks/smoothing.py --head                One Euro on the head
"""
import argparse
import hashlib
import sys
import time
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import make_smoothing_spline

from trackviz import cache, orientation, pose
from trackviz.io import skillcorner as sc
from trackviz.kinematics import MAX_SPEED_MS, SG_ORDER, SG_WINDOW, run_starts
from trackviz.viz.paths import ARROW_M, ARROW_S

SHEET = Path(__file__).with_name("smoothing.prereg.md")
FPS, DT = sc.FPS, 1 / sc.FPS
COLUMNS = ["frame_id", "period", "player_id", "x", "y"]
MIN_RUN = 51                          # frames; every window below fits, the longest twice over
REF_K, REF_ALSO = 2, (1, 5)           # pose frames each side of the reference's displacement
HARD_LAG, HARD_SHARE = 5, 0.10        # the hard accelerations: half a second each side, a tenth
MARGIN = ARROW_M[0] / ARROW_S         # m/s that move an arrow's tip by its own stroke
ONE_ARROW = 1 / 22                    # of the player-frames: one arrow a frame
PRESENT, RAW = f"savgol {SG_WINDOW}/{SG_ORDER}", "central difference"
SHIFTS = (-2, -1, 1, 2)
N_BOOT, SEED = 1000, 20261129
EDGE, CONSTANT_TOL = 10, 0.05         # frames off a known track's ends, and m/s off the constant


def _butterworth(p: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Run both ways over the longest padding every run allows: scipy's shorter default leaves a
    0.5 Hz filter off a steady run a second into it."""
    return np.gradient(signal.sosfiltfilt(sos, p, padlen=MIN_RUN - 1), DT)


def _rts(p: np.ndarray, order: int, log_qr: float) -> np.ndarray:
    """Imported here, in whichever process runs it: pynumdiff warns on import that three convex
    methods need CVXPY, none of them used."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="tvrdiff, robustdiff", category=UserWarning)
        from pynumdiff.kalman_smooth import rtsdiff
    return rtsdiff(p, DT, order, log_qr, forwardbackward=True)[1]


def _spline(p: np.ndarray, lam: float | None) -> np.ndarray:
    t = np.arange(len(p)) * DT
    return make_smoothing_spline(t, p, lam=lam).derivative()(t)


def _whittaker(p: np.ndarray, order: int, lamb: float | str) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):    # REML's log of a residual of zero
        return np.gradient(signal.whittaker_henderson(p, lamb=lamb, order=order).x, DT)


def configs() -> dict[str, tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Every configuration of the sheet by name: its family, and the function from one
    coordinate of one run, in metres at FPS, to its velocity in m/s."""
    c = {RAW: ("control", lambda p: np.gradient(p, DT))}
    for w in (5, 7, 9, 11, 15, 21):
        for o in (2, 4):
            c[f"savgol {w}/{o}"] = ("Savitzky-Golay", partial(
                signal.savgol_filter, window_length=w, polyorder=o, deriv=1, delta=DT,
                mode="interp"))
    for o in (2, 4):
        for hz in (0.5, 0.75, 1, 1.5, 2, 3):
            sos = signal.butter(o, hz, fs=FPS, output="sos")
            c[f"butterworth {o}/{hz:g} Hz"] = ("Butterworth", partial(_butterworth, sos=sos))
    for o in (1, 2, 3):
        for q in (*range(-9, 10, 2), 12, 16):       # pynumdiff's own seeds (optimize.py)
            c[f"rts {o}/{q}"] = ("Kalman RTS", partial(_rts, order=o, log_qr=float(q)))
    for lam in (None, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        name = "gcv" if lam is None else f"{lam:g}"
        c[f"spline {name}"] = ("smoothing spline", partial(_spline, lam=lam))
    for o in (2, 3):
        for lamb in ("reml", 0.1, 1.0, 10.0, 100.0, 1000.0):
            c[f"whittaker {o}/{lamb if lamb == 'reml' else f'{lamb:g}'}"] = (
                "Whittaker-Henderson", partial(_whittaker, order=o, lamb=lamb))
    return c


FAMILIES = ("Savitzky-Golay", "Butterworth", "Kalman RTS", "smoothing spline",
            "Whittaker-Henderson")


def runs(players: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The players table sorted by player, period and frame, and the [start, end) rows of each of
    its runs, cut where `trackviz.kinematics.velocities` cuts them."""
    p = players.sort_values(["player_id", "period", "frame_id"], ignore_index=True)
    x, y = p["x"].to_numpy(float), p["y"].to_numpy(float)
    missing = ~(np.isfinite(x) & np.isfinite(y))
    step = np.hypot(np.diff(x), np.diff(y)) * FPS
    starts = run_starts(p["frame_id"].to_numpy(), p["player_id"].to_numpy(),
                        p["period"].to_numpy(),
                        cut=(step > MAX_SPEED_MS) | missing[1:] | missing[:-1])
    return p, np.c_[starts, np.r_[starts[1:], len(p)]]


def velocity(p: pd.DataFrame, bounds: np.ndarray, fn: Callable) -> np.ndarray:
    """(rows, 2) one configuration's vx and vy over a sorted players table, NaN outside the runs
    of MIN_RUN frames or more."""
    xy = p[["x", "y"]].to_numpy(float)
    v = np.full(xy.shape, np.nan)
    for i, j in bounds[bounds[:, 1] - bounds[:, 0] >= MIN_RUN]:
        for k in (0, 1):
            v[i:j, k] = fn(xy[i:j, k])
    return v


def acceleration(p: pd.DataFrame, bounds: np.ndarray) -> np.ndarray:
    """The size of the second difference of the delivered positions over HARD_LAG frames each
    side, in m/s², NaN within HARD_LAG frames of a run's end: read off no candidate."""
    xy, a = p[["x", "y"]].to_numpy(float), np.full(len(p), np.nan)
    lag = HARD_LAG
    for i, j in bounds[bounds[:, 1] - bounds[:, 0] >= MIN_RUN]:
        d2 = xy[i + 2 * lag:j] - 2 * xy[i + lag:j - lag] + xy[i:j - 2 * lag]
        a[i + lag:j - lag] = np.hypot(*d2.T) / (lag * DT) ** 2
    return a


# ── the tracks of known velocity ─────────────────────────────────────────────────────────────

def tracks() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Four tracks by name: positions (n, 2) in metres at FPS, rounded to the centimetre as the
    provider's are, and the velocity (n, 2) they were integrated from. The accelerations are set
    here as hard efforts."""
    fine = 1000
    def sampled(seconds: float, speed: Callable, heading: Callable) -> tuple:
        t = np.arange(0, seconds + 0.5 / fine, 1 / fine)
        v = speed(t)[:, None] * np.c_[np.cos(heading(t)), np.sin(heading(t))]
        k = slice(None, None, round(fine / FPS))
        return np.round(cumulative_trapezoid(v, dx=1 / fine, axis=0, initial=0)[k], 2), v[k]
    still = np.zeros_like
    return {
        "constant": sampled(6.0, lambda t: np.full_like(t, 5.0), still),
        "start": sampled(6.5, lambda t: np.clip(3.0 * (t - 1.5), 0.0, 7.0), still),
        "stop": sampled(6.0, lambda t: np.clip(6.0 - 4.0 * (t - 2.0), 0.0, 6.0), still),
        "cut": sampled(5.5, lambda t: np.full_like(t, 4.0),
                       lambda t: np.clip((t - 2.5) / 0.5, 0.0, 1.0) * np.pi / 2),
    }


HALTED = round((2.0 + 6.0 / 4.0 + 0.5) * FPS)      # the stop's frame half a second after the halt


def known() -> pd.DataFrame:
    """Every configuration on the four tracks: its largest error on the constant one and its root
    mean squared error on the others, away from the ends, and the speed it draws half a second
    after the halt."""
    rows = {}
    for name, (_, fn) in configs().items():
        row = {}
        for track, (xy, true) in tracks().items():
            v = np.c_[fn(xy[:, 0]), fn(xy[:, 1])]
            err = np.hypot(*(v - true)[EDGE:-EDGE].T)
            row[track] = err.max() if track == "constant" else np.sqrt(np.mean(err ** 2))
            if track == "stop":
                row["after the halt"] = float(np.hypot(*v[HALTED]))
        rows[name] = row
    return pd.DataFrame(rows).T


def print_known(table: pd.DataFrame) -> None:
    print(f"Known tracks, m/s: the largest error on the constant one, the root mean squared error "
          f"on the others, {EDGE} frames off each end, and the speed drawn half a second after "
          "the halt\n")
    print("| configuration | constant | start | stop | after the halt | cut |\n|---|---:|---:|---:|"
          "---:|---:|")
    for name, r in table.iterrows():
        print(f"| {name} | {r['constant']:.3f} | {r['start']:.3f} | {r['stop']:.3f} | "
              f"{r['after the halt']:.3f} | {r['cut']:.3f} |")
    off = left_out(table)
    print(f"\n{len(table) - len(off)} of {len(table)} configurations within {CONSTANT_TOL} m/s of "
          f"the constant track" + (f"; off it and left out of the data: {off}" if off else ""))


def left_out(table: pd.DataFrame) -> list[str]:
    """The configurations that cannot draw a steady run, by `known`'s table."""
    return table.index[~(table["constant"] <= CONSTANT_TOL)].tolist()


# ── the reference and the population ─────────────────────────────────────────────────────────

def reference(match_id: int) -> pd.DataFrame:
    """The mid-hip's velocity at each even tracking frame it is resolved on, per player: its
    displacement over k pose frames each side, rx<k> and ry<k> in m/s, for REF_K and REF_ALSO."""
    target = cache.path("pose_joints", match_id)
    if not cache.fresh(target, {"jsonl.zip": pose.archive(match_id)}):
        pose.load_joints(match_id)
    hip = pd.read_parquet(target, columns=["pose_frame_id", "player_id", "midHip_x", "midHip_y"])
    hip = hip.dropna().set_index(["player_id", "pose_frame_id"]).astype(float)
    at = hip.index[hip.index.get_level_values(1) % 5 == 0]
    who, q = at.get_level_values(0), at.get_level_values(1)
    out = pd.DataFrame({"player_id": who, "frame_id": q * 2 // 5})
    for k in (REF_K, *REF_ALSO):
        ends = [hip.reindex(pd.MultiIndex.from_arrays([who, q + s])).to_numpy() for s in (-k, k)]
        out[[f"rx{k}", f"ry{k}"]] = (ends[1] - ends[0]) * pose.POSE_FPS / (2 * k)
    return out


def population(match_id: int) -> tuple[pd.DataFrame, dict]:
    """The rows the measure reads in one pose match: every even tracking frame of a player in a
    run of MIN_RUN frames or more with a reference under the speed limit. `row` indexes the
    sorted players table of `runs`."""
    p, bounds = runs(cache.load(match_id, columns=COLUMNS))
    long = np.zeros(len(p), bool)
    for i, j in bounds[bounds[:, 1] - bounds[:, 0] >= MIN_RUN]:
        long[i:j] = True
    p["row"], p["accel"] = np.arange(len(p)), acceleration(p, bounds)
    ref = reference(match_id)
    pop = p.loc[long, ["row", "frame_id", "player_id", "accel"]].merge(
        ref[np.isfinite(ref[f"rx{REF_K}"])], on=["frame_id", "player_id"])
    fast = np.hypot(pop[f"rx{REF_K}"], pop[f"ry{REF_K}"]) > MAX_SPEED_MS
    counts = {"player rows": len(p), "in runs of MIN_RUN+": int(long.sum()),
              "with a reference": len(pop), "reference past the speed limit": int(fast.sum())}
    return pop[~fast].reset_index(drop=True), counts


def _file(out: Path, match_id: int, name: str) -> Path:
    return out / str(match_id) / (name.replace("/", "_").replace(" ", "_") + ".npy")


def _save(target: Path, a: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npy")
    np.save(tmp, a.astype("float32"))
    tmp.replace(target)


def at_reference(match_id: int, name: str, out: Path) -> None:
    """One configuration's velocity at one match's population rows, saved; for the two controls,
    also read SHIFTS frames early and late, NaN where that leaves the run."""
    if _file(out, match_id, name).exists():
        return
    p, bounds = runs(cache.load(match_id, columns=COLUMNS))
    rows = pd.read_parquet(out / f"population_{match_id}.parquet", columns=["row"])["row"]
    rows = rows.to_numpy()
    v = velocity(p, bounds, configs()[name][1])
    if name in (PRESENT, RAW):
        run_of = np.repeat(np.arange(len(bounds)), bounds[:, 1] - bounds[:, 0])
        for s in SHIFTS:
            there = np.clip(rows + s, 0, len(p) - 1)
            same = (rows + s == there) & (run_of[there] == run_of[rows])
            _save(_file(out, match_id, f"{name} @{s:+d}"), np.where(same[:, None], v[there],
                                                                     np.nan))
    _save(_file(out, match_id, name), v[rows])


def run(out: Path, jobs: int) -> None:
    """The known tracks first, then every configuration at every pose match's population rows,
    one file each, a file that is there skipped."""
    table = known()
    print_known(table)
    out.mkdir(parents=True, exist_ok=True)
    for m in pose.matches():
        pop, counts = population(m)
        pop.to_parquet(out / f"population_{m}.parquet")
        print(f"{m}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items())
              + f"; population {len(pop):,} rows of {pop.player_id.nunique()} players")
    skip = left_out(table)
    tasks = [(m, n) for n in configs() if n not in skip for m in pose.matches()]
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=jobs)(delayed(at_reference)(m, n, out) for m, n in tasks)
    print(f"{len(tasks)} tasks, {time.perf_counter() - t0:.1f} s with {jobs} jobs")


# ── the measure ──────────────────────────────────────────────────────────────────────────────

def squared_errors(out: Path, match_id: int,
                   names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One match's squared difference to the reference per population row and configuration of
    `names`, in m²/s², on the rows where every kept configuration draws a speed under the limit;
    the rows themselves; and what was left out. A configuration with no number on some row is
    left out, named."""
    pop = pd.read_parquet(out / f"population_{match_id}.parquet")
    shifted = [f"{n} @{s:+d}" for n in (PRESENT, RAW) for s in SHIFTS]
    v = {n: np.load(_file(out, match_id, n)).astype(float) for n in names + shifted}
    broken = [n for n in names if not np.isfinite(v[n]).all()]
    kept = [n for n in names if n not in broken]
    slow = np.all([np.hypot(*v[n].T) <= MAX_SPEED_MS for n in kept], axis=0)
    ref = {k: pop[[f"rx{k}", f"ry{k}"]].to_numpy() for k in (REF_K, *REF_ALSO)}
    cols = {n: ((v[n] - ref[REF_K]) ** 2).sum(1) for n in kept + shifted}
    cols["zero"] = (ref[REF_K] ** 2).sum(1)
    cols |= {f"{n} |{k}": ((v[n] - ref[k]) ** 2).sum(1) for k in REF_ALSO for n in kept}
    err = pd.DataFrame(cols)
    left = {"configurations with no number on some row": broken,
            "rows with a speed past the limit in some configuration": int((~slow).sum())}
    return err[slow].reset_index(drop=True), pop[slow].reset_index(drop=True), left


def interval(sums: np.ndarray, counts: np.ndarray,
             rng: np.random.Generator) -> tuple[float, float, float]:
    """A mean over rows from per-player sums and counts, and its 95% interval over N_BOOT
    resamples of the players."""
    take = rng.integers(0, len(sums), (N_BOOT, len(sums)))
    lo, hi = np.percentile(sums[take].sum(1) / counts[take].sum(1), [2.5, 97.5])
    return sums.sum() / counts.sum(), lo, hi


def arrows(match_id: int, names: list[str]) -> dict:
    """How often each configuration's arrow differs from the present filter's by more than MARGIN
    in one match, over every player-frame of a run of MIN_RUN frames or more, and over the
    HARD_SHARE of them that accelerate hardest."""
    p, bounds = runs(cache.load(match_id, columns=COLUMNS))
    table = configs()
    present = velocity(p, bounds, table[PRESENT][1])
    a = acceleration(p, bounds)
    hard = a >= np.nanquantile(a, 1 - HARD_SHARE)
    out = {}
    for n in names:
        gap = np.hypot(*(velocity(p, bounds, table[n][1]) - present).T)
        ok = np.isfinite(gap)
        out[n] = {"rows": int(ok.sum()), "changed": int((gap[ok] > MARGIN).sum()),
                  "hard rows": int((ok & hard).sum()),
                  "hard changed": int((gap[ok & hard] > MARGIN).sum()),
                  "median": float(np.median(gap[ok])), "p95": float(np.percentile(gap[ok], 95))}
    return out


def report(out: Path, jobs: int, figure: str | None) -> None:
    table, ids = configs(), pose.matches()
    assert len(ids) == 2, "the sheet's split is two pose matches, one choosing and one scoring"
    known_table = known()
    print_known(known_table)
    skip = left_out(known_table)
    err, pop, left = {}, {}, {}
    for m in ids:
        err[m], pop[m], left[m] = squared_errors(out, m, [n for n in table if n not in skip])
        print(f"{m}: {len(pop[m]):,} rows of {pop[m].player_id.nunique()} players; left out, "
              + "; ".join(f"{k}: {v}" for k, v in left[m].items()))
    kept = [n for n in table if all(n in err[m] for m in ids)]
    family = {f: [n for n in kept if table[n][0] == f] for f in FAMILIES}
    mse = pd.DataFrame({m: err[m][kept].mean() for m in ids})
    hard = {m: (pop[m].accel >= pop[m].accel.quantile(1 - HARD_SHARE)).to_numpy() for m in ids}

    print(f"\nMean squared difference to the reference, m²/s², the present filter {PRESENT}; "
          f"a velocity of zero scores {', '.join(f'{err[m].zero.mean():.4f}' for m in ids)}\n")
    print(f"| configuration | family | {ids[0]} | {ids[1]} |\n|---|---|---:|---:|")
    for n in kept:
        print(f"| {n} | {table[n][0]} | {mse.loc[n, ids[0]]:.5f} | {mse.loc[n, ids[1]]:.5f} |")

    # each fold chooses on one match and scores on the other, never the same
    chosen = {f: {score: mse.loc[family[f], choose].idxmin()
                  for choose, score in (ids, ids[::-1])} for f in FAMILIES}
    print("\n| family | chosen on | configuration | scored on |\n|---|---|---|---|")
    for f in FAMILIES:
        for choose, score in (ids, ids[::-1]):
            assert choose != score
            print(f"| {f} | {choose} | {chosen[f][score]} | {score} |")

    def paired(a: dict, b: dict, rows: dict, also: str = "") -> tuple[float, float, float]:
        """The mean over both scoring matches of configuration a's squared error less b's, on
        `rows`, with its interval over players; `also` reads another reference's errors."""
        sums, counts = [], []
        for m in ids:
            d = (err[m][a[m] + also] - err[m][b[m] + also]).where(rows[m])
            g = d.groupby(pop[m].player_id.to_numpy())
            sums.append(g.sum().to_numpy())
            counts.append(g.count().to_numpy())
        sums, counts = np.concatenate(sums), np.concatenate(counts)
        return interval(sums[counts > 0], counts[counts > 0], np.random.default_rng(SEED))

    every = {m: np.ones(len(pop[m]), bool) for m in ids}
    present = dict.fromkeys(ids, PRESENT)
    ship = {f: mse.loc[family[f]].mean(axis=1).idxmin() for f in FAMILIES}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        changed = Parallel(n_jobs=jobs)(delayed(arrows)(m, [*ship.values(), RAW])
                                        for m in sc.match_ids())
    share = {n: sum(c[n]["changed"] for c in changed) / sum(c[n]["rows"] for c in changed)
             for n in changed[0]}
    hard_share = {n: sum(c[n]["hard changed"] for c in changed)
                  / sum(c[n]["hard rows"] for c in changed) for n in changed[0]}
    stop_present = known_table.loc[PRESENT, "after the halt"]

    print(f"\nd, the chosen configuration's mean squared difference less the present filter's on "
          f"the scoring match, both folds pooled, with its 95% interval over {N_BOOT} resamples "
          f"of players; the configuration that would ship, the lowest over both matches, with "
          f"the share of arrows it changes by more than {MARGIN:.2f} m/s over "
          f"{len(sc.match_ids())} matches and the speed it draws after the known halt "
          f"({PRESENT}: {stop_present:.3f} m/s)\n")
    print("| family | d [95%] | d, hard accelerations [95%] | would ship | arrows changed | "
          "of the hard | after the halt |\n|---|---:|---:|---|---:|---:|---:|")
    result = {}
    for f in FAMILIES:
        d, dh = paired(chosen[f], present, every), paired(chosen[f], present, hard)
        stop = known_table.loc[ship[f], "after the halt"]
        result[f] = {"d": d, "improves": d[2] < 0, "hard": dh[1] <= 0,
                     "stop": stop <= stop_present + CONSTANT_TOL,
                     "arrows": share[ship[f]] >= ONE_ARROW}
        print(f"| {f} | {d[0]:+.5f} [{d[1]:+.5f}, {d[2]:+.5f}] | {dh[0]:+.5f} [{dh[1]:+.5f}, "
              f"{dh[2]:+.5f}] | {ship[f]} | {share[ship[f]]:.2%} | {hard_share[ship[f]]:.2%} | "
              f"{stop:.3f} |")
    raw = paired(dict.fromkeys(ids, RAW), present, every)
    print(f"| control, {RAW} | {raw[0]:+.5f} [{raw[1]:+.5f}, {raw[2]:+.5f}] | | | "
          f"{share[RAW]:.2%} | {hard_share[RAW]:.2%} | "
          f"{known_table.loc[RAW, 'after the halt']:.3f} |")

    print("\nThe same d against the reference over other spans, deciding nothing:")
    for k in REF_ALSO:
        cells = [f"{f} {paired(chosen[f], present, every, f' |{k}')[0]:+.5f}" for f in FAMILIES]
        print(f"  {k} pose frames each side: " + ", ".join(cells))

    print("\nRead early or late, the mean squared difference less the unshifted one's:")
    aligned = True
    for n in (PRESENT, RAW):
        cells = []
        for s in SHIFTS:
            gap = np.concatenate([(err[m][f"{n} @{s:+d}"] - err[m][n]).dropna() for m in ids])
            aligned &= bool(gap.mean() > 0)
            cells.append(f"{s:+d} frames {gap.mean():+.5f}")
        print(f"  {n}: " + ", ".join(cells))
    print("  " + ("each scores best unshifted: the two clocks are aligned" if aligned else
                  "a shifted reading scores better: the reference cannot judge, nothing is read"))

    passing = [f for f in FAMILIES if all(result[f][k] for k in ("improves", "hard", "stop",
                                                                 "arrows"))] if aligned else []
    print("\nVerdict, from the sheet's rule:")
    for f in FAMILIES:
        r = result[f]
        print(f"  {f}: " + ("improves on the present filter" if r["improves"] else
                            "does not improve on the present filter")
              + ("" if r["hard"] else ", loses on the hard accelerations")
              + ("" if r["stop"] else ", draws more speed after the halt")
              + ("" if r["arrows"] else f", changes fewer than one arrow in {1 / ONE_ARROW:.0f}"))
    if not passing:
        print(f"  no family replaces {PRESENT}, which stays")
    else:
        best = min(passing, key=lambda f: result[f]["d"][0])
        take = best
        if best != "Savitzky-Golay" and "Savitzky-Golay" in passing:
            gap = paired(chosen["Savitzky-Golay"], chosen[best], every)
            print(f"  Savitzky-Golay less {best}: {gap[0]:+.5f} [{gap[1]:+.5f}, {gap[2]:+.5f}]")
            take = "Savitzky-Golay" if gap[1] <= 0 <= gap[2] else best
        print(f"  {ship[take]} replaces {PRESENT} (lowest d: {best})")
    if figure:
        draw(out, ids, err, pop, mse, family, ship, figure)


def draw(out: Path, ids: list[int], err: dict, pop: dict, mse: pd.DataFrame, family: dict,
         ship: dict, path: str) -> None:
    """The data behind the measure: the reference's speed beside the present filter's and each
    shipping configuration's over the hardest acceleration of one player's longest stretch, each
    configuration's score less the present filter's on both matches, and that gap by how hard
    the player accelerates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = ids[1]
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)
    who = pop[m].loc[pop[m].accel.idxmax(), "player_id"]
    at = pop[m].loc[pop[m].accel.idxmax(), "frame_id"]
    near = ((pop[m].player_id == who) & pop[m].frame_id.between(at - 40, at + 40)).to_numpy()
    t = (pop[m].frame_id[near] - at) * DT
    full = pd.read_parquet(out / f"population_{m}.parquet")
    index = full.reset_index().merge(pop[m][near][["row"]], on="row")["index"].to_numpy()
    ax[0].plot(t, np.hypot(pop[m][f"rx{REF_K}"], pop[m][f"ry{REF_K}"])[near], color="0.6", lw=3,
               label="pose mid-hip, the reference")
    for n in dict.fromkeys([PRESENT, RAW, *ship.values()]):
        ax[0].plot(t, np.hypot(*np.load(_file(out, m, n))[index].T), label=n,
                   lw=2.4 if n == PRESENT else 1.2, color="k" if n == PRESENT else None)
    ax[0].set(title=f"{m}, player {who}: speed about his hardest acceleration",
              xlabel="seconds", ylabel="m/s")
    ax[0].legend(frameon=False, fontsize=8)
    for k, (f, names) in enumerate(family.items()):
        gap = mse.loc[names].sub(mse.loc[PRESENT], axis=1)
        ax[1].plot(gap[ids[0]], gap[ids[1]], "o", ms=5, label=f, color=f"C{k}")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set(title=f"Mean squared difference less {PRESENT}'s, m²/s²", xlabel=str(ids[0]),
              ylabel=str(ids[1]))
    ax[1].set_xscale("symlog", linthresh=0.005)
    ax[1].set_yscale("symlog", linthresh=0.005)
    ax[1].legend(frameon=False, fontsize=8)
    band = pd.qcut(pop[m].accel, 10, labels=False)
    for n in dict.fromkeys([RAW, *ship.values()]):
        ax[2].plot((err[m][n] - err[m][PRESENT]).groupby(band.to_numpy()).mean(), "o-", ms=4,
                   label=n)
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set(title=f"{m}: the same gap by tenth of acceleration", xlabel="tenth, hardest last",
              ylabel="m²/s²")
    ax[2].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=110)
    print(f"figure: {path}", file=sys.stderr)


# ── the positions, before any smoother ───────────────────────────────────────────────────────

SEGMENT, LAGS = 128, 5


def _spectrum(c: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    """Welch's power spectrum of one coordinate's step velocity, summed over its segments."""
    k = (len(c) - 1 - SEGMENT) // (SEGMENT // 2) + 1
    return signal.welch(np.diff(c) * fs, fs=fs, nperseg=SEGMENT)[1] * k, k


def look_tracking(match_id: int) -> dict:
    p, bounds = runs(cache.load(match_id, columns=COLUMNS))
    xy = p[["x", "y"]].to_numpy(float)
    length = bounds[:, 1] - bounds[:, 0]
    psd, segments, acf, energy = np.zeros(SEGMENT // 2 + 1), 0, np.zeros(LAGS + 1), 0.0
    for i, j in bounds[length >= 2 * SEGMENT]:
        for c in xy[i:j].T:
            s, k = _spectrum(c, FPS)
            psd, segments = psd + s, segments + k
            d2 = np.diff(c, 2) - np.diff(c, 2).mean()
            acf += [np.dot(d2[:len(d2) - lag], d2[lag:]) for lag in range(LAGS + 1)]
            energy += np.dot(d2, d2)
    return {"length": length, "psd": psd, "segments": segments, "acf": acf / energy}


def look_pose(match_id: int) -> dict:
    """The mid-hip alone at its 25 fps, and against the tracked point on the frames both have."""
    cols = ["pose_frame_id", "period", "player_id", "midHip_x", "midHip_y"]
    j = pd.read_parquet(cache.path("pose_joints", match_id), columns=cols).dropna()
    j = j.sort_values(["player_id", "period", "pose_frame_id"], ignore_index=True)
    hip = j[["midHip_x", "midHip_y"]].to_numpy(float)
    starts = run_starts(j.pose_frame_id.to_numpy(), j.player_id.to_numpy(), j.period.to_numpy())
    psd, segments = np.zeros(SEGMENT // 2 + 1), 0
    for i, n in zip(starts, np.diff(np.r_[starts, len(j)])):
        if n >= 2 * SEGMENT:
            for c in hip[i:i + n].T:
                s, k = _spectrum(c, pose.POSE_FPS)
                psd, segments = psd + s, segments + k
    j["frame_id"] = pose.tracking_frame(j.pose_frame_id)
    both = j[j.frame_id % 2 == 0].astype({"frame_id": int}).merge(
        cache.load(match_id, columns=["frame_id", "player_id", "x", "y"]),
        on=["frame_id", "player_id"]).sort_values(["player_id", "period", "frame_id"])
    starts = run_starts(both.frame_id.to_numpy() // 2, both.player_id.to_numpy(),
                        both.period.to_numpy())
    seg, fs = 32, FPS / 2
    cross, own, its, n_seg = np.zeros(seg // 2 + 1, complex), 0.0, 0.0, 0
    for i, n in zip(starts, np.diff(np.r_[starts, len(both)])):
        if n >= 2 * seg:
            for a, b in (("x", "midHip_x"), ("y", "midHip_y")):
                t, h = (np.diff(both[c].to_numpy(float)[i:i + n]) * fs for c in (a, b))
                k = (n - 1 - seg) // (seg // 2) + 1
                cross += signal.csd(t, h, fs=fs, nperseg=seg)[1] * k
                own += signal.welch(t, fs=fs, nperseg=seg)[1] * k
                its += signal.welch(h, fs=fs, nperseg=seg)[1] * k
                n_seg += k
    gap = np.hypot(both.x - both.midHip_x, both.y - both.midHip_y)
    return {"psd": psd / segments, "coherence": np.abs(cross) ** 2 / (own * its),
            "common": len(both), "gap": float(gap.median())}


def look(path: str, jobs: int) -> None:
    ids = sc.match_ids()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        t = Parallel(n_jobs=jobs)(delayed(look_tracking)(m) for m in ids)
        p = Parallel(n_jobs=min(jobs, len(pose.matches())))(delayed(look_pose)(m)
                                                           for m in pose.matches())
    f = np.fft.rfftfreq(SEGMENT, DT)
    length = np.concatenate([r["length"] for r in t])
    psd = sum(r["psd"] for r in t) / sum(r["segments"] for r in t)
    acf = np.array([r["acf"] for r in t])[:, 1:]
    at = lambda hz, freqs=f: int(np.argmin(np.abs(freqs - hz)))    # noqa: E731
    share = np.cumsum(psd) / psd.sum()
    dip = (f > 0.9) & (f < 1.5)
    exact = np.random.default_rng(SEED).uniform(0, 1, 200 * SEGMENT)
    rounding = signal.welch(np.diff(np.round(exact, 2) - exact) * FPS, fs=FPS,
                            nperseg=SEGMENT)[1]
    print(f"tracking: {len(ids)} matches, {length.sum():,} player rows, {len(length):,} runs of a "
          f"median {np.median(length):.0f} frames; "
          f"{length[length >= MIN_RUN].sum() / length.sum():.2%} of the rows in runs of {MIN_RUN} "
          "frames or more")
    print(f"  power of the step between two frames under 0.5 Hz {share[at(0.5)]:.1%}, under 1 Hz "
          f"{share[at(1)]:.1%}; its lowest point between 0.9 and 1.5 Hz at "
          f"{f[dip][np.argmin(psd[dip])]:.2f} Hz")
    print("  (m/s)²/Hz at " + ", ".join(f"{hz:g} Hz {psd[at(hz)]:.5f}"
                                         for hz in (0.25, 0.5, 1, 2, 3, 5)))
    top = (f >= 3) & (f < FPS / 2)
    print(f"  from 3 Hz up, {psd[top].mean() / rounding[top].mean():.2f} times the power that "
          "rounding to the centimetre gives alone")
    print("  autocorrelation of the second differences at lags 1 to 5, mean over the matches "
          + ", ".join(f"{v:+.2f}" for v in acf.mean(0)) + f"; lowest in any match {acf.min():+.2f} "
          "(white noise: -0.67, +0.17, 0)")
    fp, fc = np.fft.rfftfreq(SEGMENT, 1 / pose.POSE_FPS), np.fft.rfftfreq(32, 2 * DT)
    for m, r in zip(pose.matches(), p):
        floor = [r["psd"][at(hz, fp)] / psd[at(hz)] for hz in (1, 2, 3, 5)]
        print(f"pose {m}: {r['common']:,} frames in common, a median {r['gap']:.2f} m from the "
              f"tracked point; coherence with it "
              + ", ".join(f"{r['coherence'][at(hz, fc)]:.2f} at {fc[at(hz, fc)]:.2f} Hz"
                          for hz in (0.16, 0.31, 0.62, 0.94))
              + "; its step's power over the tracking's at 1, 2, 3 and 5 Hz "
              + ", ".join(f"{v:.0f}" for v in floor))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
    ax[0].loglog(f[1:], psd[1:], color="k")
    ax[0].loglog(f[1:], rounding[1:], color="C3", ls="--",
                 label="rounding to the centimetre alone")
    ax[0].set(title="Tracking: power of the step velocity, 10 fps", xlabel="Hz",
              ylabel="(m/s)²/Hz")
    ax[1].bar(np.arange(1, LAGS + 1), acf.mean(0), color="0.3")
    ax[1].plot([1, 2, 3], [-2 / 3, 1 / 6, 0], "o--", color="C3", label="white noise")
    ax[1].set(title="Autocorrelation of the second differences", xlabel="lag, frames")
    for m, r in zip(pose.matches(), p):
        ax[2].loglog(fp[1:], r["psd"][1:], label=str(m))
        ax[3].plot(fc[1:], r["coherence"][1:], label=str(m))
    ax[2].loglog(f[1:], psd[1:], color="k", ls=":", label="tracking")
    ax[2].set(title="Pose: power of the mid-hip's step velocity, 25 fps", xlabel="Hz")
    ax[3].set(title="Coherence, tracked point and mid-hip, 5 fps", xlabel="Hz", ylim=(0, 1))
    for a in (ax[0], ax[1], ax[2], ax[3]):
        a.legend(frameon=False)
    fig.savefig(path, dpi=110)
    print(f"figure: {path}", file=sys.stderr)


# ── One Euro on the head, exploratory ────────────────────────────────────────────────────────

HEAD_GRID = [(c, b) for c in (0.5, 1.0, 2.0) for b in (0.0, 0.01, 0.1, 1.0)]


def one_euro(angle: np.ndarray, mincutoff: float, beta: float) -> np.ndarray:
    """A run of angles through Casiez et al.'s filter, on sine and cosine as
    `orientation.smooth_angles` filters them, sample by sample at the pose's rate."""
    from OneEuroFilter import OneEuroFilter
    out = []
    for c in (np.sin(angle), np.cos(angle)):
        f = OneEuroFilter(freq=pose.POSE_FPS, mincutoff=mincutoff, beta=beta)
        out.append([f(float(v), k / pose.POSE_FPS) for k, v in enumerate(c, start=1)])
    return np.arctan2(*out)


def _lag(a: np.ndarray, b: np.ndarray, most: int = 12) -> int:
    """Pose frames by which `a`'s angular velocity trails `b`'s, by their best correlation."""
    da, db = np.diff(np.unwrap(a)), np.diff(np.unwrap(b))
    score = [np.dot(da[max(s, 0):len(da) + min(s, 0)], db[max(-s, 0):len(db) + min(-s, 0)])
             for s in range(-most, most + 1)]
    return int(np.argmax(score)) - most


def head() -> None:
    """Exploratory, deciding nothing: One Euro beside the centred Savitzky-Golay the package
    smooths the head with, on a turn of known shape and on the measured head angles."""
    fps, rng = pose.POSE_FPS, np.random.default_rng(SEED)
    a = pd.concat([pose.load_angles(m).assign(match=m) for m in pose.matches()])
    a = a.sort_values(["match", "player_id", "pose_frame_id"], ignore_index=True)
    joints = pd.concat([pd.read_parquet(cache.path("pose_joints", m), columns=[
        "nose_x", "nose_y", "lEar_x", "lEar_y", "rEar_x", "rEar_y"]) for m in pose.matches()])
    lever = np.hypot(joints.nose_x - (joints.lEar_x + joints.rEar_x) / 2,
                     joints.nose_y - (joints.lEar_y + joints.rEar_y) / 2).median()
    sigma = float(np.arctan2(a.nose_err.median() / 100, lever))
    t = np.arange(0, 6, 1 / fps)
    ramp = np.clip((t - 2.0) / 0.6, 0, 1) - np.clip((t - 3.6) / 0.6, 0, 1)
    true = np.radians(90.0) * 0.5 * (1 - np.cos(np.pi * ramp))
    noisy = true + sigma * rng.standard_normal(len(t))
    centred = lambda x: orientation.smooth_angles(x, np.arange(len(x)), np.zeros(len(x)))  # noqa: E731
    rmse = lambda x: np.degrees(np.sqrt(np.mean(orientation.angular_error(x, true) ** 2)))  # noqa: E731
    print(f"One Euro on the head, exploratory. A 90 degree turn in 0.6 s and back, with noise of "
          f"{np.degrees(sigma):.1f} degrees, the nose's median stated radius of "
          f"{a.nose_err.median():.1f} cm at the median nose-to-ears lever of {lever * 100:.1f} "
          "cm\n")
    starts = run_starts(a.pose_frame_id.to_numpy(), a.player_id.to_numpy(), a.match.to_numpy())
    long = [(i, n) for i, n in zip(starts, np.diff(np.r_[starts, len(a)])) if n >= 250][:400]
    raw = [a.head_angle.to_numpy()[i:i + n] for i, n in long]
    smooth = [centred(r) for r in raw]
    turn = lambda x: np.abs(np.diff(np.unwrap(x))).sum()    # noqa: E731
    print("| filter | error on the turn, degrees | lag on it, ms | lag on the measured heads, ms "
          "| their total turning, of the unsmoothed |\n|---|---:|---:|---:|---:|")
    base = sum(turn(r) for r in raw)
    print(f"| unsmoothed | {rmse(noisy):.2f} | {_lag(noisy, true) / fps * 1000:.0f} | 0 | 100% |")
    print(f"| centred savgol {orientation.SMOOTH_WINDOW}/{orientation.SMOOTH_ORDER} | "
          f"{rmse(centred(noisy)):.2f} | {_lag(centred(noisy), true) / fps * 1000:.0f} | 0 | "
          f"{sum(turn(s) for s in smooth) / base:.0%} |")
    for c, b in HEAD_GRID:
        mine = [one_euro(r, c, b) for r in raw]
        lag = np.median([_lag(m, s) for m, s in zip(mine, smooth)])
        print(f"| one euro, mincutoff {c:g}, beta {b:g} | {rmse(one_euro(noisy, c, b)):.2f} | "
              f"{_lag(one_euro(noisy, c, b), true) / fps * 1000:.0f} | {lag / fps * 1000:.0f} | "
              f"{sum(turn(m) for m in mine) / base:.0%} |")
    print(f"\n{len(long)} runs of 250 pose frames or more of the measured head; a lag is the "
          "shift of the best correlation of the angular velocities, in steps of 40 ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="The smoothing of the velocity that is drawn.")
    parser.add_argument("--look", metavar="PNG", help="the positions' spectrum, no smoother run")
    parser.add_argument("--known", action="store_true", help="the tracks of known velocity")
    parser.add_argument("--run", metavar="OUT", type=Path, help="every configuration, saved")
    parser.add_argument("--report", metavar="OUT", type=Path, help="the preregistered measure")
    parser.add_argument("--figure", metavar="PNG", help="with --report, the data behind it")
    parser.add_argument("--head", action="store_true", help="One Euro on the head, exploratory")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(f"sheet {SHEET.name} sha256 {hashlib.sha256(SHEET.read_bytes()).hexdigest()}")
    if args.look:
        look(args.look, args.jobs)
    if args.known:
        print_known(known())
    if args.run:
        run(args.run, args.jobs)
    if args.report:
        report(args.report, args.jobs, args.figure)
    if args.head:
        head()


if __name__ == "__main__":
    main()
