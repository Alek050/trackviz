"""The value field V(x) of dangerous accessible space: which xG of the shot's location alone
forecasts goals best, out of match, on every match's open-play shots taken with the foot.
Preregistered in das_xg.prereg.md, whose sha256 it prints as it runs.

V(x) weighs every spot of the pitch (Bischofberger & Baca 2026, Eq. 10), so its xG reads the
location alone: what describes a real shot (a set piece, a header, the pressure or the keeper at
the kick) does not exist at a spot nobody shot from. The candidates:

- library        accessible-space 2.1.1's prefit logistic regression on the distance to the goal
                 mouth and its opening angle, computed as the package computes them, the angle with
                 the goal at 52.5 m on every pitch (interface.py:796-808, utility.py:78-114);
- library_refit  the same two features with each match's goal line, refitted here;
- surface        distance to the goal's centre and the visible angle of a 7.32 m mouth (Robberechts
                 & Davis 2020, Eq. 1) on each pitch, an unpenalised logistic regression;
- distance       distance to the goal's centre alone, standardised, with L2 at C = 1;
- base rate      the training matches' scoring rate, and a shuffled-label control.

A shot is a player possession ending in a shot; its label is a goal of the shooter's team right
after it, game_interruption_after == "goal_for" on its own row. It is open play when neither its
possession nor the assist, the same team's pass just before in the period, started from a corner or
a free kick (set pieces out, as Martens et al. 2026 remove them), and V(x) values the reception of a
ground pass or a carry, so headers are out. Its location is the event's own (x_end, y_end), which
the provider mirrors to attack +x, against the goal line of that match's pitch.

Split: leave one match out. Brier is the main metric, with its skill against the out-of-fold base
rate, AUC, and ECE in ten equal-count bins; 95% intervals from 1,000 bootstrap resamples of matches,
and each candidate's paired Brier difference against library_refit on the same resamples. The
shuffled-label control reads the mean over N_PERM permutations (das_xg.deviation-2026-11-12.md).

Run: python docs/research/checks/das_xg.py --figure shots.png    the data, before any score
     python docs/research/checks/das_xg.py --score                the preregistered measure
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from accessible_space.interface import _get_danger
from accessible_space.utility import _opening_angle_to_goal
from scipy.special import expit
from scipy.stats import mannwhitneyu

from trackviz import style, xg
from trackviz.io import skillcorner as sc

SHEET = Path(__file__).with_name("das_xg.prereg.md")
GOAL, MISS = style.PRESETS["trackviz"]["danger"], style.GREYS[400]
LIBRARY_GOAL_X = 52.5        # utility.py:112, the goal line the package's angle assumes
HALF_MOUTH = 7.32 / 2
N_BOOT, SEED = 1000, 20261111
N_PERM = 200          # the control's permutations (das_xg.deviation-2026-11-12.md)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """The candidates' inputs: the package's two features with each pitch's goal line
    (`trackviz.xg.features`) and the library's angle on its 52.5 m goal, and the distance and
    visible angle to the goal's centre."""
    x, y, gx = (df[c].to_numpy(float) for c in ("x", "y", "goal_x"))
    dx = np.clip(gx - x, 0.0, None)
    lib = xg.features(x, y, gx)
    return pd.DataFrame({
        "lib_dist": lib[:, 0],
        "lib_angle_525": _opening_angle_to_goal(x, y),
        "lib_angle": lib[:, 1],
        "dist": np.hypot(dx, y),
        "angle": np.arctan2(2 * HALF_MOUTH * dx, dx ** 2 + y ** 2 - HALF_MOUTH ** 2),
    }, index=df.index)


# the candidates fitted here: their columns, and whether the column is standardised and penalised
# as a default scikit-learn pipeline would (StandardScaler, LogisticRegression with C = 1)
CANDIDATES = {"library_refit": (["lib_dist", "lib_angle"], False),
              "surface": (["dist", "angle"], False),
              "distance": (["dist"], True)}


def out_of_fold(df: pd.DataFrame, label: np.ndarray) -> pd.DataFrame:
    """Each candidate's forecast of every shot from a fit on the other matches alone."""
    f = features(df)
    out = pd.DataFrame(index=df.index)
    out["library"] = _get_danger(f.lib_dist.to_numpy(), f.lib_angle_525.to_numpy())
    for name in [*CANDIDATES, "base rate"]:
        out[name] = np.nan
    for m in df.match_id.unique():
        test, train = (df.match_id == m).to_numpy(), (df.match_id != m).to_numpy()
        out.loc[test, "base rate"] = label[train].mean()
        for name, (cols, scaled) in CANDIDATES.items():
            X, Xt = f.loc[train, cols].to_numpy(), f.loc[test, cols].to_numpy()
            if scaled:
                mu, sd = X.mean(0), X.std(0)
                X, Xt = (X - mu) / sd, (Xt - mu) / sd
            b = xg.logistic(X, label[train], l2=1.0 if scaled else 0.0)
            out.loc[test, name] = expit(b[0] + Xt @ b[1:])
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins of the forecast."""
    order = np.argsort(p, kind="stable")
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean())
                     for b in np.array_split(order, bins)) / len(p))


def scores(p: np.ndarray, y: np.ndarray, base: np.ndarray) -> dict:
    brier = float(np.mean((p - y) ** 2))
    got = y.astype(bool)
    auc = (mannwhitneyu(p[got], p[~got]).statistic / (got.sum() * (~got).sum())
           if 0 < got.sum() < len(y) else np.nan)
    return {"Brier": brier, "BSS": 1 - brier / float(np.mean((base - y) ** 2)), "AUC": auc,
            "ECE": ece(p, y)}


def control(df: pd.DataFrame, label: np.ndarray) -> np.ndarray:
    """The shuffled-label control as das_xg.deviation-2026-11-12.md rewrote it: library_refit's
    BSS fitted on permutations 1 to N_PERM of the goals, each its own seed, scored on the true."""
    out = []
    for i in range(1, N_PERM + 1):
        s = out_of_fold(df, np.random.default_rng([SEED, i]).permutation(label))
        out.append(scores(s["library_refit"].to_numpy(), label, s["base rate"].to_numpy())["BSS"])
    return np.array(out)


def report(df: pd.DataFrame, oof: pd.DataFrame, label: np.ndarray, shuffled: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    matches = df.match_id.unique()
    rows = {m: np.flatnonzero((df.match_id == m).to_numpy()) for m in matches}
    names = ["library", "library_refit", "surface", "distance", "base rate"]
    point = {n: scores(oof[n].to_numpy(), label, oof["base rate"].to_numpy()) for n in names}
    boot = {n: [] for n in names}
    diff = {n: [] for n in names}
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[m] for m in rng.choice(matches, len(matches))])
        y, base = label[idx], oof["base rate"].to_numpy()[idx]
        ref = np.mean((oof["library_refit"].to_numpy()[idx] - y) ** 2)
        for n in names:
            s = scores(oof[n].to_numpy()[idx], y, base)
            boot[n].append(s)
            diff[n].append(s["Brier"] - ref)
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5])    # noqa: E731
    print(f"{len(df)} shots, {int(label.sum())} goals, {len(matches)} matches; "
          f"{N_BOOT} resamples of matches\n")
    print("| candidate | Brier | BSS [95%] | AUC [95%] | ECE | Brier - library_refit [95%] |")
    print("|---|---:|---:|---:|---:|---:|")
    for n in names:
        b = pd.DataFrame(boot[n])
        lo, hi = ci(b["BSS"])
        alo, ahi = ci(b["AUC"])
        dlo, dhi = ci(diff[n])
        s = point[n]
        print(f"| {n} | {s['Brier']:.4f} | {s['BSS']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{s['AUC']:.3f} [{alo:.3f}, {ahi:.3f}] | {s['ECE']:.4f} | "
              f"{s['Brier'] - point['library_refit']['Brier']:+.4f} [{dlo:+.4f}, {dhi:+.4f}] |")
    s = scores(shuffled["library_refit"].to_numpy(), label, shuffled["base rate"].to_numpy())
    print(f"\nShuffled labels, library_refit scored against the true goals, the first pass's one "
          f"permutation: BSS {s['BSS']:+.3f}")
    null = control(df, label)
    print(f"The control as rewritten: mean BSS over {N_PERM} permutations {null.mean():+.4f} "
          f"({'passes' if null.mean() <= 0 else 'a code fault: the measure stops'}); "
          f"{(null > 0).sum()} of {N_PERM} above 0, 95% of them in "
          f"[{np.percentile(null, 2.5):+.4f}, {np.percentile(null, 97.5):+.4f}]")


def figure(df: pd.DataFrame, path: str) -> None:
    """The kept shots on a half pitch, goals marked, and their distance and angle by outcome."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = features(df)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    x = df.x - df.goal_x + LIBRARY_GOAL_X
    for g, c, z in ((False, MISS, 1), (True, GOAL, 2)):
        k = df.goal.to_numpy() == g
        ax[0].scatter(x[k], df.y[k], s=10, c=c, zorder=z, label="goal" if g else "no goal")
    ax[0].plot([52.5, 52.5], [-HALF_MOUTH, HALF_MOUTH], c="k", lw=3)
    ax[0].plot([52.5, 36, 36, 52.5], [-20.16, -20.16, 20.16, 20.16], c="k", lw=0.8)
    ax[0].set(xlim=(0, 54), ylim=(-34, 34), aspect="equal",
              title="Kept shots, goal line moved to 52.5")
    ax[0].legend(loc="lower left")
    for a, col, unit in ((ax[1], "dist", "m"), (ax[2], "angle", "rad")):
        bins = np.linspace(0, f[col].max(), 30)
        for g, c in ((False, MISS), (True, GOAL)):
            a.hist(f[col][df.goal.to_numpy() == g], bins=bins, color=c, alpha=0.7, density=True,
                   label="goal" if g else "no goal")
        a.set(title=f"{col} ({unit})")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description="Which location xG makes the DAS value field.")
    parser.add_argument("--figure", help="draw the kept shots to this file and stop")
    parser.add_argument("--score", action="store_true", help="run the preregistered measure")
    args = parser.parse_args()
    print(f"sheet {SHEET.name} sha256 {hashlib.sha256(SHEET.read_bytes()).hexdigest()}")
    every = pd.concat([xg.shots(m) for m in sc.match_ids()], ignore_index=True)
    print(f"{len(every)} shots, {int(every.goal.sum())} goals")
    for reason, n in every.left_out[every.left_out != ""].value_counts().items():
        print(f"  left out, {reason}: {n}")
    df = every[every.left_out == ""].reset_index(drop=True)
    print(f"kept {len(df)} shots, {int(df.goal.sum())} goals, in {df.match_id.nunique()} matches")
    if args.figure:
        figure(df, args.figure)
    if not args.score:
        return
    label = df.goal.to_numpy(float)
    oof = out_of_fold(df, label)
    shuffled = out_of_fold(df, np.random.default_rng(SEED).permutation(label))
    report(df, oof, label, shuffled)


if __name__ == "__main__":
    main()
