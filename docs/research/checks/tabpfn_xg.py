"""TabPFN's xG of a shot's location, for the figures drawn here and outside the package: the
figures of dangerous space and OBSO weigh each spot by it, while the package takes its user's xG
(`trackviz.accessible_space.Value`) and ships its own location logistic (`trackviz.xg`).

The model is TabPFN v2 (tabpfn 9.2.0), whose weights download without an account and carry the
Prior Labs License v1.1, Apache 2.0 with attribution, so a figure drawn with it says "Built with
PriorLabs-TabPFN". It reads the package's two features, the distance to the goal mouth and its
opening angle with each pitch's goal line (`trackviz.xg.features`), on das_xg.py's population:
every match's open-play shots taken with the foot. Where nobody shot it climbs again, so the
figures take it within the distance most shots were taken from and the package's logistic past it
(EDGE).

Its card is exploratory, with no sheet: das_xg.py's folds (leave one match out) and metrics, Brier
with its skill against the out-of-fold base rate, AUC and ECE, 95% intervals from 1,000 bootstrap
resamples of matches, and the paired Brier difference against library_refit, the package's own.

    value = tabpfn_xg.value()       # f(x, y, goal), for AccessibleSpace(xg=value)

Run: HF_HUB_DISABLE_TELEMETRY=1 python docs/research/checks/tabpfn_xg.py --surface PNG
     HF_HUB_DISABLE_TELEMETRY=1 python docs/research/checks/tabpfn_xg.py --card
"""
import argparse
from collections.abc import Callable

import das_xg
import numpy as np
import pandas as pd

from trackviz import xg
from trackviz.io import skillcorner as sc

# percentiles of the shots' distance to the goal mouth: TabPFN within the first, the package's
# logistic past the second. Past its shots TabPFN climbs again, to 0.086 in the own half against
# the logistic's 0.001 (--surface), and those spots weigh much accessible space.
EDGE = (95, 99)


def kept() -> pd.DataFrame:
    """das_xg.py's shots: every match's, the left-out ones dropped."""
    every = pd.concat([xg.shots(m) for m in sc.match_ids()], ignore_index=True)
    return every[every.left_out == ""].reset_index(drop=True)


def model(seed: int = das_xg.SEED):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, random_state=seed)


def _features(df: pd.DataFrame) -> np.ndarray:
    return xg.features(*(df[c].to_numpy(float) for c in ("x", "y", "goal_x")))


def value(seed: int = das_xg.SEED,
          raw: bool = False) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """An xG of a spot from TabPFN fitted on every kept shot, as the layers take one: f(x, y, goal)
    at spots in the attack's frame, the attacked goal line at x = goal. TabPFN within the distance
    EDGE[0]% of the shots were taken from, the package's logistic past EDGE[1]%'s, linear between;
    with `raw`, TabPFN everywhere."""
    df = kept()
    X = _features(df)
    clf = model(seed).fit(X, df.goal.to_numpy(float))
    near, far = np.percentile(X[:, 0], EDGE)
    coef = xg.fit()

    def f(x: np.ndarray, y: np.ndarray, goal: float) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        spots = xg.features(x.ravel(), y.ravel(), np.full(x.size, goal))
        w = np.ones(len(spots)) if raw else np.clip((far - spots[:, 0]) / (far - near), 0, 1)
        p = np.zeros(len(spots))
        p[w > 0] = clf.predict_proba(spots[w > 0])[:, 1]
        tail = xg.value(x.ravel(), y.ravel(), goal, coef)
        return (w * p + (1 - w) * tail).reshape(x.shape)

    return f


def out_of_fold(df: pd.DataFrame, label: np.ndarray) -> np.ndarray:
    """TabPFN's forecast of every shot from a fit on the other matches alone."""
    X, p = _features(df), np.full(len(df), np.nan)
    for m in df.match_id.unique():
        test = (df.match_id == m).to_numpy()
        p[test] = model().fit(X[~test], label[~test]).predict_proba(X[test])[:, 1]
    return p


def card(df: pd.DataFrame) -> None:
    label = df.goal.to_numpy(float)
    oof = das_xg.out_of_fold(df, label)[["library_refit", "base rate"]]
    oof.insert(0, "tabpfn", out_of_fold(df, label))
    rng = np.random.default_rng(das_xg.SEED)
    matches = df.match_id.unique()
    rows = {m: np.flatnonzero((df.match_id == m).to_numpy()) for m in matches}
    point = {n: das_xg.scores(oof[n].to_numpy(), label, oof["base rate"].to_numpy()) for n in oof}
    boot = {n: [] for n in oof}
    for _ in range(das_xg.N_BOOT):
        idx = np.concatenate([rows[m] for m in rng.choice(matches, len(matches))])
        y, base = label[idx], oof["base rate"].to_numpy()[idx]
        ref = np.mean((oof["library_refit"].to_numpy()[idx] - y) ** 2)
        for n in oof:
            s = das_xg.scores(oof[n].to_numpy()[idx], y, base)
            boot[n].append(s | {"diff": s["Brier"] - ref})
    print(f"Exploratory, no sheet. {len(df)} shots, {int(label.sum())} goals, {len(matches)} "
          f"matches; {das_xg.N_BOOT} resamples of matches\n")
    print("| xG | Brier | BSS [95%] | AUC [95%] | ECE | Brier - library_refit [95%] |")
    print("|---|---:|---:|---:|---:|---:|")
    for n in oof:
        b, s = pd.DataFrame(boot[n]), point[n]
        (lo, hi), (alo, ahi), (dlo, dhi) = (np.nanpercentile(b[c], [2.5, 97.5])
                                            for c in ("BSS", "AUC", "diff"))
        print(f"| {n} | {s['Brier']:.4f} | {s['BSS']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
              f"{s['AUC']:.3f} [{alo:.3f}, {ahi:.3f}] | {s['ECE']:.4f} | "
              f"{s['Brier'] - point['library_refit']['Brier']:+.4f} [{dlo:+.4f}, {dhi:+.4f}] |")


def surface(path: str) -> None:
    """V(x) by TabPFN and by the package's logistic, from the attacked goal line out to the other
    one on a 105 m pitch, on one colour scale, with the kept shots over them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    goal = 52.5
    gx, gy = np.meshgrid(np.linspace(-52.5, 52.5, 211), np.linspace(-34, 34, 137))
    fields = {"TabPFN v2, raw": value(raw=True)(gx, gy, goal),
              "TabPFN v2, as the figures use it": value()(gx, gy, goal),
              "package, trackviz.xg": xg.value(gx, gy, goal, xg.fit())}
    top = max(float(f.max()) for f in fields.values())
    df = kept()
    sx = df.x.to_numpy(float) - df.goal_x.to_numpy(float) + goal
    fig, ax = plt.subplots(1, 4, figsize=(24, 4.4))
    for a, (name, f) in zip(ax, fields.items()):
        im = a.imshow(f, origin="lower", extent=(-52.5, 52.5, -34, 34), vmin=0, vmax=top,
                      cmap="magma")
        a.scatter(sx, df.y, s=4, c="w", alpha=0.5)
        a.set(title=f"{name}: max {f.max():.3f}, own half max {f[:, gx[0] < 0].max():.4f}",
              aspect="equal")
        fig.colorbar(im, ax=a, shrink=0.8)
    centre = gy.shape[0] // 2
    for name, f in fields.items():
        ax[3].plot(goal - gx[centre], f[centre], label=name)
    ax[3].set(xlabel="distance to the goal line on the centre line (m)", ylabel="xG",
              title="along the centre line")
    ax[3].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser(description="TabPFN's xG of a location, for the figures.")
    parser.add_argument("--surface", help="draw V(x) by TabPFN and by the package to this file")
    parser.add_argument("--card", action="store_true", help="the exploratory card")
    args = parser.parse_args()
    if args.surface:
        surface(args.surface)
    if args.card:
        card(kept())


if __name__ == "__main__":
    main()
