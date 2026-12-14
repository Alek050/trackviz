"""Who marks whom: Franks, Miller, Bornn & Goldsberry's (2015) model fitted on these matches, as
`marking.prereg.md` fixes it, whose sha256 every run prints.

`--extract DIR` writes each match's stretches of organised defence to DIR, with every attacker 30 s
later for the control, one worker a match. `--fit DIR` runs the measure on them: the three starts
on every match, the model and the control fitted with one match left out and scored on it, each
match's own fit, and the main metric with its bootstrap interval; it writes every fit to
`runs.json` and the measure to `results.json`, both in DIR. Where the measure reads marking, the
shipped start is what the layer then draws, written under the data's `derived/` to the digits the
measure prints (`trackviz.refits`, `trackviz.marking.published`); where it does not, nothing is
written, the layer keeps the fit it had and the run exits with an error.
`--figure DIR PNG` draws each defender's offset from the spot of the attacker he most likely marks,
the model's against the control's, from the shipped fit.

    python docs/research/checks/marking.py --extract DIR --jobs 20
    python docs/research/checks/marking.py --fit DIR --jobs 20
    python docs/research/checks/marking.py --figure DIR offsets.png
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from trackviz import marking, refits
from trackviz.io.skillcorner import match_ids
from trackviz.scene import Scene

SHEET = Path(__file__).with_name("marking.prereg.md")
BLOCKS = ("low_block", "medium_block", "high_block")
LINE_UP = 10            # outfield players a side; a short-handed side's stretches are left out
SHIFT = 300             # the control's attackers, 30 s later at 10 fps
STARTS = (((1 / 3, 1 / 3, 1 / 3), 5.0, 0.9), ((0.62, 0.11, 0.27), 2.0, 0.99),
          ((0.9, 0.05, 0.05), 10.0, 0.5))
TOL_GAMMA, TOL_RHO, MAX_ITER = 1e-6, 1e-7, 1000
BUDGET = 50_000         # padded frames a chunk of stretches holds, which bounds a worker's memory
BOOT, SEED = 1000, 0


# ── extraction ──────────────────────────────────────────────────────────────────────────────────

def later(scene: Scene, s: marking.Stretch) -> np.ndarray:
    """(T, K, 2) each attacker of `s` SHIFT frames on, NaN where he is not tracked then or the
    period has changed."""
    f = s.frames + SHIFT
    rows = scene.between(int(f[0]), int(f[-1]))
    rows = rows[rows["player_id"].isin(set(s.attackers))]
    if rows.empty:
        return np.full((len(f), len(s.attackers), 2), np.nan)
    xy = rows.pivot(index="frame_id", columns="player_id", values=["x", "y"])
    out = np.stack([xy[c].reindex(index=f, columns=s.attackers).to_numpy(float)
                    for c in ("x", "y")], -1)
    same = (scene.frames["period"].reindex(f).to_numpy()
            == scene.frames.loc[s.frames, "period"].to_numpy())
    out[~same] = np.nan
    return out


def extract(match_id: int, out: Path) -> dict:
    """One match's stretches of organised defence and the control's attackers, to
    out/<match_id>.npz; returns what was kept and left out, in frames."""
    scene = Scene.load(match_id)
    roster = scene.match.roster
    keepers = set(roster.loc[roster["position"] == "GK", "player_id"])
    ph = scene.phases[scene.phases["team_out_of_possession_phase_type"].isin(BLOCKS)]
    keep, short = [], 0
    for row in ph.itertuples():
        defending = "away" if row.team_in_possession_id == scene.match.team_ids["home"] else "home"
        for s in marking.stretches(scene, int(row.frame_start), int(row.frame_end), defending,
                                   keepers):
            if len(s.defenders) == LINE_UP and len(s.attackers) == LINE_UP:
                keep.append((s, later(scene, s)))
            else:
                short += len(s.frames)
    cat = {"d": [s.d for s, _ in keep], "o": [s.o for s, _ in keep], "later": [x for _, x in keep],
           "ball": [s.ball for s, _ in keep], "frames": [s.frames for s, _ in keep],
           "goal": [np.tile(s.goal, (len(s.frames), 1)) for s, _ in keep],
           "stretch": [np.full(len(s.frames), i) for i, (s, _) in enumerate(keep)]}
    np.savez(out / f"{match_id}.npz", **{k: np.concatenate(v) for k, v in cat.items()})
    return {"match": match_id, "phases": len(ph), "stretches": len(keep),
            "frames": int(sum(len(s.frames) for s, _ in keep)), "short_handed_frames": short}


# ── the model's EM ──────────────────────────────────────────────────────────────────────────────

def load(folder: Path, match_id: int) -> dict:
    """A match's arrays, kept to the frames where the control has every attacker, so model and
    control read the same frames, and cut into stretches where a frame was dropped."""
    z = dict(np.load(folder / f"{match_id}.npz"))
    ok = np.isfinite(z["later"]).all((1, 2))
    new = np.r_[True, (z["stretch"][1:] != z["stretch"][:-1]) | ~ok[:-1]]
    z["stretch"] = np.cumsum(new) - 1
    return {k: v[ok] for k, v in z.items()}


def chunks(data: list[dict]) -> list[list[tuple[int, int, int]]]:
    """The stretches of `data` as (match index, first row, length), shortest first, grouped so
    that a group padded to its longest holds at most BUDGET frames."""
    segs = []
    for m, z in enumerate(data):
        starts = np.flatnonzero(np.r_[True, z["stretch"][1:] != z["stretch"][:-1]])
        segs += [(m, int(a), int(b - a)) for a, b in zip(starts, np.r_[starts[1:], len(z["d"])])]
    segs.sort(key=lambda s: s[2])
    out, cur = [], []
    for s in segs:
        if cur and s[2] * (len(cur) + 1) > BUDGET:
            out.append(cur)
            cur = []
        cur.append(s)
    return out + ([cur] if cur else [])


def estep(data: list[dict], groups: list, gamma: np.ndarray, sigma: float, rho: float,
          variant: str) -> np.ndarray:
    """The E-step's sufficient statistics over every chunk: Syy, S11, S12, S22, s1, s2, the
    defender-frames, the expected stays, the transitions and the log-likelihood. y is a defender's
    offset from the goal, x1 an attacker's and x2 the ball's, so the spot is G + g_o x1 + g_b x2."""
    st = np.zeros(10)
    for group in groups:
        n, length = len(group), max(s[2] for s in group)
        d, o = np.zeros((length, n, LINE_UP, 2)), np.zeros((length, n, LINE_UP, 2))
        ball, goal = np.zeros((length, n, 2)), np.zeros((length, n, 2))
        valid = np.zeros((length, n), bool)
        for i, (m, a, k) in enumerate(group):
            z = data[m]
            d[:k, i], o[:k, i] = z["d"][a:a + k], z[variant][a:a + k]
            ball[:k, i], goal[:k, i], valid[:k, i] = z["ball"][a:a + k], z["goal"][a:a + k], True
        at = marking.spots(o.reshape(-1, LINE_UP, 2), ball.reshape(-1, 2),
                           goal.reshape(-1, 1, 2), tuple(gamma))
        log_e = marking.log_emissions(d.reshape(-1, LINE_UP, 2), at, sigma)
        log_e = log_e.reshape(length, n, LINE_UP, LINE_UP) * valid[:, :, None, None]
        post, stays, ll = marking.forward_backward(log_e.reshape(length, n * LINE_UP, LINE_UP),
                                                   rho, np.repeat(valid, LINE_UP, 1))
        w = post.reshape(length, n, LINE_UP, LINE_UP) * valid[:, :, None, None]
        y, x1, x2 = d - goal[:, :, None], o - goal[:, :, None], ball - goal
        wk = w.sum(2)
        st += [(np.square(y).sum(-1) * valid[..., None]).sum(),
               (wk * np.square(x1).sum(-1)).sum(),
               (wk * (x1 * x2[:, :, None]).sum(-1)).sum(),
               LINE_UP * (np.square(x2).sum(-1) * valid).sum(),
               np.einsum("lnjk,lnjc,lnkc->", w, y, x1),
               ((y * x2[:, :, None]).sum(-1) * valid[..., None]).sum(),
               LINE_UP * valid.sum(), stays.sum(), LINE_UP * valid[1:].sum(), ll.sum()]
    return st


def mstep(st: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Section 2.1's M-step: the weights by least squares weighed by the posteriors, under their
    sum of 1; sigma from the weighted residuals, two coordinates each; rho from the stays."""
    syy, s11, s12, s22, s1, s2, n, stays, moves, _ = st
    g_o, g_b = np.linalg.solve([[s11, s12], [s12, s22]], [s1, s2])
    resid = (syy - 2 * g_o * s1 - 2 * g_b * s2 + g_o ** 2 * s11 + 2 * g_o * g_b * s12
             + g_b ** 2 * s22)
    return np.array([g_o, g_b, 1 - g_o - g_b]), float(np.sqrt(resid / (2 * n))), stays / moves


def fit(data: list[dict], start: tuple, variant: str) -> dict:
    """EM from `start` until no weight moves by TOL_GAMMA and rho by TOL_RHO, or MAX_ITER; the
    log-likelihood is a last E-step's, at the parameters returned."""
    groups = chunks(data)
    gamma, sigma, rho = np.array(start[0], float), float(start[1]), float(start[2])
    it = 0
    for it in range(1, MAX_ITER + 1):
        new_gamma, sigma, new_rho = mstep(estep(data, groups, gamma, sigma, rho, variant))
        moved = np.abs(new_gamma - gamma).max(), abs(new_rho - rho)
        gamma, rho = new_gamma, new_rho
        if moved[0] <= TOL_GAMMA and moved[1] <= TOL_RHO:
            break
    st = estep(data, groups, gamma, sigma, rho, variant)
    return {"gamma": gamma.tolist(), "sigma": sigma, "rho": rho, "iterations": it,
            "loglik": float(st[9]), "defender_frames": int(st[6])}


def score(z: dict, params: dict, variant: str) -> tuple[float, int]:
    """The log-likelihood of one match's frames at `params`, and its defender-frames."""
    st = estep([z], chunks([z]), np.array(params["gamma"]), params["sigma"], params["rho"],
               variant)
    return float(st[9]), int(st[6])


def task(folder: Path, kind: str, ids: list[int], held: int | None, start: int,
         variant: str) -> dict:
    """One fit, run in a worker: on every match ("pool"), every match but `held`, which it then
    scores ("lomo"), or `held` alone ("match")."""
    on = [m for m in ids if m != held] if kind == "lomo" else [held] if kind == "match" else ids
    out = fit([load(folder, m) for m in on], STARTS[start], variant)
    out |= {"kind": kind, "held": held, "start": start, "variant": variant}
    if kind == "lomo":
        out["held_loglik"], out["held_frames"] = score(load(folder, held), out, variant)
    return out


def interval(x: np.ndarray) -> tuple[float, float]:
    """The 95% interval of the mean of `x` over BOOT resamples of its entries, the matches."""
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report(runs: list[dict], counts: list[dict]) -> dict:
    """The measure as the sheet reads it, printed, and returned for results.json."""
    pool = sorted((r for r in runs if r["kind"] == "pool" and r["variant"] == "o"),
                  key=lambda r: r["start"])
    shipped = max(pool, key=lambda r: r["loglik"])
    control = next(r for r in runs if r["kind"] == "pool" and r["variant"] == "later")
    print(f"counts: {sum(c['phases'] for c in counts)} block phases, "
          f"{sum(c['stretches'] for c in counts)} stretches, {sum(c['frames'] for c in counts)} "
          f"frames kept, {sum(c['short_handed_frames'] for c in counts)} short-handed frames out; "
          f"{shipped['defender_frames']} defender-frames with the control's attackers tracked")
    for r in pool + [control]:
        print(f"pool {r['variant']:5s} start {r['start']}: gamma {np.round(r['gamma'], 4)}, "
              f"sigma {r['sigma']:.3f} m, rho {r['rho']:.5f}, {r['iterations']} iterations, "
              f"loglik {r['loglik']:.1f}")
    spread = np.ptp([r["gamma"] for r in pool], axis=0).max()
    print(f"starts within {spread:.2e} of each other on every weight "
          f"[{'within' if spread <= 0.01 else 'NOT within'} 0.01]")
    own = np.array([r["gamma"] for r in runs if r["kind"] == "match"])
    print(f"each match's own fit: gamma mean {np.round(own.mean(0), 3)}, sd "
          f"{np.round(own.std(0, ddof=1), 3)}, range {np.round(own.min(0), 3)} to "
          f"{np.round(own.max(0), 3)} (the paper: 0.62 ± 0.02 over 100 games)")
    held = {(r["held"], r["variant"]): r for r in runs if r["kind"] == "lomo"}
    ids = sorted({m for m, _ in held})
    diff = np.array([held[(m, "o")]["held_loglik"] / held[(m, "o")]["held_frames"]
                     - held[(m, "later")]["held_loglik"] / held[(m, "later")]["held_frames"]
                     for m in ids])
    lo, hi = interval(diff)
    reads = lo > 0 and shipped["gamma"][0] > control["gamma"][0]
    print(f"held-out log-likelihood per defender-frame, model minus control, mean "
          f"{diff.mean():.4f} [{lo:.4f}, {hi:.4f}] over {len(ids)} matches; gamma_o "
          f"{shipped['gamma'][0]:.4f} against the control's {control['gamma'][0]:.4f}: "
          f"{'the model reads marking' if reads else 'FAILURE: it does not read marking'}")
    return {"sheet_sha256": sha256(), "shipped": shipped, "control": control, "pool": pool,
            "own": own.tolist(), "held_out_difference": diff.tolist(), "interval": [lo, hi],
            "reads_marking": bool(reads), "counts": counts, "runs": runs}


# ── the figure ──────────────────────────────────────────────────────────────────────────────────

def figure(folder: Path, path: Path) -> None:
    """Each defender's distance from the spot of the attacker he most likely marks, at the
    shipped fit, for the model and the control, on every frame kept."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((folder / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for variant, name in (("o", "model"), ("later", "control, attackers 30 s on")):
        p = res["shipped"] if variant == "o" else res["control"]
        far = []
        for m in res["counts"]:
            z = load(folder, m["match"])
            at = marking.spots(z[variant], z["ball"], z["goal"][:, None], tuple(p["gamma"]))
            dist = np.hypot(*(z["d"][:, :, None] - at[:, None]).transpose(3, 0, 1, 2))
            for s in np.unique(z["stretch"]):
                rows = z["stretch"] == s
                le = marking.log_emissions(z["d"][rows], at[rows], p["sigma"])
                post = marking.forward_backward(le, p["rho"])[0]
                far.append(np.take_along_axis(dist[rows], post.argmax(-1)[..., None], -1).ravel())
        ax.hist(np.concatenate(far), bins=np.arange(0, 30.5, 0.5), histtype="step", density=True,
                label=name)
    ax.set_xlabel("distance from the spot of the attacker most likely marked, m")
    ax.set_ylabel("share of defender-frames per metre")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def sha256() -> str:
    return hashlib.sha256(SHEET.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", type=Path, help="write each match's stretches to this folder")
    ap.add_argument("--fit", type=Path, help="run the measure on the stretches in this folder")
    ap.add_argument("--figure", nargs=2, type=Path, metavar=("DIR", "PNG"))
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    print(f"marking.prereg.md sha256 {sha256()}")
    ids = match_ids()
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=True)
        counts = Parallel(n_jobs=args.jobs)(delayed(extract)(m, args.extract) for m in ids)
        (args.extract / "counts.json").write_text(json.dumps(counts, indent=1))
        print(f"{len(counts)} matches, {sum(c['frames'] for c in counts)} frames kept")
    if args.fit:
        counts = json.loads((args.fit / "counts.json").read_text())
        ids = [c["match"] for c in counts]
        jobs = ([("pool", None, s, "o") for s in range(len(STARTS))] + [("pool", None, 0, "later")]
                + [("lomo", m, 0, v) for m in ids for v in ("o", "later")]
                + [("match", m, 0, "o") for m in ids])
        runs = Parallel(n_jobs=args.jobs)(delayed(task)(args.fit, k, ids, m, s, v)
                                          for k, m, s, v in jobs)
        (args.fit / "runs.json").write_text(json.dumps(runs, indent=1))
        res = report(runs, counts)
        (args.fit / "results.json").write_text(json.dumps(res, indent=1))
        if not res["reads_marking"]:
            sys.exit("not written: the measure fails its sheet, so the layer keeps the fit it had")
        s = res["shipped"]
        row = marking.published(s["gamma"], s["sigma"], s["rho"])
        print(f"the layer's fit, {row.to_dict('records')[0]}, written to "
              f"{refits.write(refits.MARKING, row)}")
    if args.figure:
        figure(*args.figure)


if __name__ == "__main__":
    main()
