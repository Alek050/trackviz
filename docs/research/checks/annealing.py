"""How the annealing of `trackviz.annealing` searches the dangerous space a team concedes, on
frames of one match with a player on the ball: an exploratory measure with no sheet, whose rule
of reading was fixed before its first run.

Three stages over one sample of frames, drawn once with a seed and split in two halves:

- tune, on the first half: the size of a step, the cooling and a scattered start, each variant
  at the interactive budget, to choose the defaults;
- read, on every frame: the chosen variant at the budget against a run ten times as long, the
  share of whose gain it reaches, and against two references at the same budget and inside the
  same limits, a random search (Groom et al. 2026's baseline) and databallpy's stock annealing;
- ablate, on the first half: the default through a copy of `Annealing.run` with one of its two
  changes of acceptance put back as databallpy has it, and with none as a control.

The sample's second half did not rank the variants, so the report gives it apart; it is no clean
hold-out for the second pass, whose scattered start came from reading every frame, one of that
half among them. Each frame is a task and writes a file of its own; a rerun computes only the
runs a frame's file lacks, so a variant added later costs its own runs alone. The variants after
the first seven were added in a second pass and the third stage after it, each once the last was
seen (annealing.deviation-2026-11-28.md, annealing.deviation-2026-11-29.md), and the report gives
each pass's ranking and reads every variant a pass chose. Every run goes its whole budget: the
search's patience is switched off, and the report counts the runs databallpy's default of 200
proposals could have ended sooner.

    python docs/research/checks/annealing.py OUT --jobs 8       # the three stages
    python docs/research/checks/annealing.py OUT --report --figure annealing.png
    python docs/research/checks/annealing.py OUT --time 10      # seconds a suggestion, one process
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

if TYPE_CHECKING:
    from trackviz.annealing import Objective
    from trackviz.scene import Scene

MATCH, FRAMES, SEEDS, SAMPLE_SEED = 1996435, 40, (0, 1, 2), 0
BUDGET, LONG = 500, 5000
MARKS = (50, 100, 200, 300, 500, 1000, 2000, 5000)
PATIENCE = 200                      # databallpy's own, which `suggest` keeps
# a cooling stretched over the budget: after the 30 probes, the rate that takes a move accepted
# with a chance of 0.5 at the first temperature down to 0.01 by the last proposal
STRETCHED = (math.log(0.5) / math.log(0.01)) ** (1 / (BUDGET - 30))
# the first pass: a step's size in metres and the cooling, stretched or databallpy's 0.9
FIRST = {f"step {s:g} m, {'stretched' if c is None else f'x{c:g}'}": {
    "step_m": s, "cooling_rate": STRETCHED if c is None else c, "scatter": 0}
    for s in (0.2, 0.5, 1.0) for c in (None, 0.9)}
FIRST["step 0.5 m, climb only"] = {"step_m": 0.5, "probes": BUDGET, "scatter": 0}
# the second pass: larger steps, and a start scattered inside the limits before the steps
SECOND = {f"step {s:g} m, x0.9": {"step_m": s, "cooling_rate": 0.9, "scatter": 0}
          for s in (1.5, 2.0)}
SECOND |= {f"step 1 m, x0.9, {n} scattered": {"step_m": 1.0, "cooling_rate": 0.9, "scatter": n}
           for n in (50, 100)}
TUNED = FIRST | SECOND
PASSES = (list(FIRST), list(TUNED))
DEFAULT = "step 1 m, x0.9, 100 scattered"
REFERENCES = ("random search", "databallpy as shipped")
LONG_RUN = ", long"                 # a variant's name with this after it is its run of LONG
# the third stage: the default through `reverted`, the first with nothing put back
CONTROL = "copy, nothing reverted"
ABLATION = {CONTROL: {}, "accepted against the best": {"against_best": True},
            "databallpy's temperature": {"stock_temperature": True}}


def sample(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """The frames measured, (tuned on, the others): tracked frames in play inside a player
    possession, FRAMES of them drawn without replacement, the first half to tune on."""
    ev = scene.events
    pp = ev[ev["event_type"] == "player_possession"]
    held = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(
        pp["frame_start"].astype(int), pp["frame_end"].astype(int))]))
    tracked = scene.frames.index[scene.frames["ball_x"].notna()].to_numpy()
    ok = np.intersect1d(np.intersect1d(held, tracked), np.flatnonzero(scene.in_play))
    drawn = np.random.default_rng(SAMPLE_SEED).choice(ok, FRAMES, replace=False)
    return drawn[:FRAMES // 2], drawn[FRAMES // 2:]


def trace(start: float, scores: np.ndarray) -> dict[str, float]:
    """The lowest danger found after each of MARKS proposals, from the scores of each proposal,
    minus the danger, NaN for one a limit refused."""
    best = np.minimum.accumulate(np.r_[start, np.where(np.isnan(scores), np.inf, -scores)])
    return {f"at_{k}": float(best[min(k, len(best) - 1)]) for k in MARKS}


def random_search(objective: Objective, movers: list[str], start: pd.Series, limit: float,
                  n: int, seed: int) -> np.ndarray:
    """The score of `n` frames with every mover placed at random inside his limits, each axis
    uniform within `limit` of where he stood."""
    rng = np.random.default_rng(seed)
    scores = np.empty(n)
    for i in range(n):
        row = start.copy()
        for k in movers:
            row[f"{k}_x"] += rng.uniform(-limit, limit)
            row[f"{k}_y"] += rng.uniform(-limit, limit)
        scores[i] = objective.compute(row)
    return scores


def reverted(against_best: bool = False, stock_temperature: bool = False) -> type:
    """`trackviz.annealing.Annealing` with its search copied here, so one of its two changes of
    acceptance can be put back as databallpy has it: `against_best` judges a step against the
    best score found, not the frame the search stands on, and `stock_temperature` starts the
    steps at databallpy's 100 / ln 2, with no probes. With neither it is the control, which has
    to score as `Annealing` does. It runs its whole budget and records each proposal's score."""
    from trackviz import annealing

    class Reverted(annealing.Annealing):
        def run(self) -> annealing.Recorded:
            current = deepcopy(self.frame)
            score = start = self.compute_objective(current)
            best, best_score = current, score
            losses: list[float] = []
            scores = np.full(self.num_iterations, np.nan)
            probes = 0 if stock_temperature else self.probes
            t = self.T_0 if stock_temperature else 0.0
            for i in range(1, self.num_iterations + 1):
                scattered = i <= self.scatter
                proposal = self.scattered() if scattered else self.perturbation(current)
                if proposal is current:
                    continue
                scores[i - 1] = new = self.compute_objective(proposal)
                stepping = i > self.scatter + probes
                gain = new - (best_score if against_best and stepping else score)
                if not stepping:
                    accepted = gain > 0
                    if gain < 0 and not scattered:
                        losses.append(-gain)
                else:
                    if not t and losses:
                        t, losses = -float(np.mean(losses)) / math.log(self.p_0), []
                    accepted = gain >= 0 or (t > 0 and math.exp(max(gain / t, -700.0))
                                             > self._rng.random())
                    t *= self.cooling_rate
                if accepted:
                    current, score = proposal, new
                if new > best_score:
                    best, best_score = proposal, new
            steps = pd.DataFrame({"iteration": np.arange(1, len(scores) + 1), "score": scores})
            return annealing.Recorded(best_frame=best, best_result=best_score, start=start,
                                      steps=steps)

    return Reverted


def toy(seeds: int = 10, proposals: int = 300) -> None:
    """The case tests/test_annealing.py pins databallpy's stall on, a defender 5 m from a spot
    he should close on in steps of up to 0.2 m, through `reverted` with each of the stock's two
    choices put back alone and with both: on how many seeds the search ends within 0.1 m."""
    from databallpy.optimization.optimization import (
        ObjectiveTerm,
        ObjectiveType,
        optimize_tracking_frame,
    )

    from trackviz import annealing
    from trackviz.io import Match
    from trackviz.layers import Context

    class Near(ObjectiveTerm):
        def compute(self, f: pd.Series) -> float:
            return 100.0 - float(np.hypot(f["away_3_x"], f["away_3_y"]))

    roster = pd.DataFrame({"player_id": [1, 2, 3, 4], "team": ["home", "home", "away", "away"],
                           "position": ["GK", "CF", "CB", "GK"]})
    match = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
                  roster, {})
    frame = pd.Series({"frame_id": 5, "period": 1, "ball_x": 0.0, "ball_y": 0.0, "ball_z": 0.0})
    players = pd.DataFrame({"frame_id": 5, "player_id": roster["player_id"],
                            "team": roster["team"], "x": [-48.0, 0.0, 5.0, 48.0], "y": 0.0,
                            "vx": 0.0, "vy": 0.0}).astype(
        {c: "float32" for c in ("x", "y", "vx", "vy")})
    game = annealing.Game(annealing.Bridge(Context(match, frame, players)), "home")
    print(f"\n── the toy case, a defender 5 m from a spot, {proposals} steps of up to 0.2 m, "
          f"{seeds} seeds ──")
    for name, back in (("nothing put back", {}), *list(ABLATION.items())[1:],
                       ("both put back", {"against_best": True, "stock_temperature": True})):
        left = [optimize_tracking_frame(
            game, 5, [Near(computation_type=ObjectiveType.PLAYER)], [1.0], [], reverted(**back),
            defending_players_to_optimize=["away_3"], distance_perturbation=0.2,
            num_iterations=proposals, random_state=seed).best_frame for seed in range(seeds)]
        there = sum(float(np.hypot(f["away_3_x"], f["away_3_y"])) < 0.1 for f in left)
        print(f"{name}: within 0.1 m of the spot on {there} of {seeds} seeds")


def one_frame(frame_id: int, names: list[str]) -> pd.DataFrame:
    """Every run asked of one frame, each of `names` with each seed: a tuned variant, a
    reference or one of ABLATION at BUDGET, and a variant's name with LONG_RUN after it at
    LONG."""
    from databallpy.optimization.optimization import optimize_tracking_frame
    from databallpy.optimization.simulated_annealing import SimulatedAnnealing

    from trackviz import annealing
    from trackviz.scene import Scene
    ctx = Scene.load(MATCH).at(int(frame_id))
    objective = annealing.ConcededDanger(ctx)
    start = objective.value(ctx)
    game = annealing.Game(objective.bridge, objective.team)
    row = game.tracking_data.iloc[0]
    movers = game.get_column_ids("away" if objective.team == "home" else "home")
    out = []
    for name in names:
        for seed in SEEDS:
            t = time.perf_counter()
            if name == "random search":
                scores = random_search(objective, movers, row, annealing.LIMIT_M, BUDGET, seed)
            elif name == "databallpy as shipped":
                found = optimize_tracking_frame(
                    game, int(frame_id), [objective], [1.0], [annealing.Displacement(row)],
                    SimulatedAnnealing, num_iterations=BUDGET + 1, random_state=seed,
                    verbose=False)
                # it keeps no record: its result is 0 unless a frame beat 0, which none does
                scores = np.array([found.best_result if found.best_result < 0 else -start])
            elif name in ABLATION:
                found = optimize_tracking_frame(
                    game, int(frame_id), [objective], [1.0], [annealing.Displacement(row)],
                    reverted(**ABLATION[name]), defending_players_to_optimize=movers,
                    num_iterations=BUDGET, random_state=seed, scatter_m=annealing.LIMIT_M,
                    **{k.replace("step_m", "distance_perturbation"): v
                       for k, v in TUNED[DEFAULT].items()})
                scores = found.steps["score"].to_numpy(float)
            else:
                n = LONG if name.endswith(LONG_RUN) else BUDGET
                # the whole budget: the search's own patience would end a run that stops improving
                steps = annealing.suggest(ctx, objective, iterations=n, seed=seed,
                                          patience=n + 1, **TUNED[name.removesuffix(LONG_RUN)]
                                          ).steps
                # a scattered proposal has a row per player: one score a proposal
                scores = steps.groupby("iteration")["score"].first().to_numpy(float)
            out.append({"frame_id": int(frame_id), "variant": name, "seed": seed,
                        "start": start, "seconds": time.perf_counter() - t,
                        "scored": int(np.isfinite(scores).sum())} | trace(start, scores))
    return pd.DataFrame(out)


def lacking(path: Path, names: list[str]) -> list[str]:
    """Those of `names` a frame's file does not hold with every seed."""
    have = set(map(tuple, pd.read_parquet(path, columns=["variant", "seed"]).to_numpy())
               ) if path.exists() else set()
    return [n for n in names if any((n, s) not in have for s in SEEDS)]


def frame_task(path: Path, frame_id: int, names: list[str]) -> None:
    """Run what a frame's file lacks of `names` and write it with what the file held."""
    todo = lacking(path, names)
    new = one_frame(frame_id, todo)
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old["variant"].isin(todo)], new], ignore_index=True)
    new.to_parquet(path)


def stage(out: Path, tag: str, frames: np.ndarray, names: list[str], jobs: int) -> pd.DataFrame:
    """Run a stage frame by frame, each to `out`/`tag`_<frame>.parquet, only the runs its file
    lacks, and return the stage's rows for `names`."""
    paths = {int(f): out / f"{tag}_{int(f)}.parquet" for f in frames}
    todo = [f for f, p in paths.items() if lacking(p, names)]
    print(f"{tag}: {len(frames) - len(todo)} of {len(frames)} frames done, {len(todo)} to run")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=jobs)(delayed(frame_task)(paths[f], f, names) for f in todo)
    missing = [f for f, p in paths.items() if lacking(p, names)]
    if missing:
        raise RuntimeError(f"{tag}: frames {missing} did not write every run")
    rows = pd.concat([pd.read_parquet(p) for p in paths.values()], ignore_index=True)
    return rows[rows["variant"].isin(names)].reset_index(drop=True)


def choose(tuned: pd.DataFrame) -> pd.Series:
    """Each tuned variant's mean share of the best gain any of them found on the same frame and
    seed, at the budget, highest first: 1 for a variant that is the best everywhere. Frames
    where none gained are left out."""
    gain = (tuned["start"] - tuned[f"at_{BUDGET}"]).rename("gain")
    t = tuned[["frame_id", "seed", "variant"]].join(gain)
    top = t.groupby(["frame_id", "seed"])["gain"].transform("max")
    t = t[top > 0].assign(share=lambda d: d["gain"] / top[top > 0])
    return t.groupby("variant")["share"].mean().sort_values(ascending=False)


def winners(tuned: pd.DataFrame) -> list[str]:
    """The variant each pass of PASSES chose among its own, in the order of the passes and once
    each, so a run from an empty OUT reads every variant a pass chose, as the passes did."""
    return list(dict.fromkeys(choose(tuned[tuned["variant"].isin(names)]).index[0]
                              for names in PASSES))


def report(out: Path, figure: Path | None) -> None:
    """Print the measure from the runs in `out`: each pass's ranking, every variant a pass
    chose read on the frames, the third stage, and the toy case, which is run here; `figure`
    draws the last variant chosen."""
    from trackviz.scene import Scene
    tune_on, others = sample(Scene.load(MATCH))
    chosen = json.loads((out / "chosen.json").read_text())
    tuned = pd.concat([pd.read_parquet(out / f"tune_{int(f)}.parquet") for f in tune_on],
                      ignore_index=True)
    read = pd.concat([pd.read_parquet(out / f"read_{int(f)}.parquet")
                      for f in np.r_[tune_on, others]], ignore_index=True)
    print(f"match {MATCH}, {FRAMES} frames with a player on the ball (seed {SAMPLE_SEED}), "
          f"{len(SEEDS)} seeds each; budget {BUDGET} proposals, long run {LONG}")
    print(f"\nTuned on {len(tune_on)} frames, mean share of the best gain at the budget:")
    for k, names in enumerate(PASSES, 1):
        print(f"pass {k}, among its {len(names)} variants")
        print(choose(tuned[tuned["variant"].isin(names)]).round(3).to_string())
    print(f"chosen, pass by pass: {'; '.join(chosen['picked'])}")
    wide = read.pivot(index=["frame_id", "seed"], columns="variant")
    at = wide[f"at_{BUDGET}"]
    start = wide["start"]["random search"]
    rs = start - at["random search"]
    for name in chosen["picked"]:
        short, long = start - at[name], start - wide[f"at_{LONG}"][name + LONG_RUN]
        print(f"\n── {name} ──")
        for label, rows in (("all frames", start.index), ("tuned on", start.index[
                start.index.get_level_values(0).isin(tune_on)]), ("not tuned on", start.index[
                start.index.get_level_values(0).isin(others)])):
            s, g, lo = start[rows], short[rows], long[rows]
            rel, share = (g / s)[s > 0], (g / lo)[lo > 0]
            by_frame = (g - rs[rows]).groupby(level=0).mean()
            print(f"{label}: {len(rows)} runs on {rows.get_level_values(0).nunique()} frames")
            print(f"  danger on the frame, m²: median {s.median():.2f}, quartiles "
                  f"{s.quantile(.25):.2f} to {s.quantile(.75):.2f}, under 1 m² on "
                  f"{(s < 1).mean():.0%}")
            print(f"  drop at {BUDGET}: median {rel.median():.1%} of the frame's danger, "
                  f"quartiles {rel.quantile(.25):.1%} to {rel.quantile(.75):.1%}; "
                  f"{g.median():.3f} m²")
            print(f"  share of the long run's drop reached at {BUDGET}: median "
                  f"{share.median():.1%}, quartiles {share.quantile(.25):.1%} to "
                  f"{share.quantile(.75):.1%} ({len(share)} runs)")
            behind = by_frame[by_frame < 0]
            worst = f", the furthest by {-behind.min():.3f} m²" if len(behind) else ""
            print(f"  against a random search at {BUDGET}: lower danger on "
                  f"{(by_frame > 0).mean():.0%} of frames, {len(behind)} behind it{worst}; "
                  f"median difference per frame {by_frame.median():+.3f} m²; the random "
                  f"search's drop, median {(rs[rows] / s)[s > 0].median():.1%}")
        marks = [k for k in MARKS if k <= LONG]
        curve = pd.Series({k: ((start - wide[f"at_{k}"][name + LONG_RUN]) / long)[
            long > 0].median() for k in marks})
        print("lowest danger found, share of the long run's drop, by proposals (median):")
        print(curve.round(3).to_string())
        secs = read.loc[read["variant"] == name, "seconds"]
        print(f"seconds per run of {BUDGET} beside the other workers, not a timing: median "
              f"{secs.median():.1f}")
        # the patience ends a run at a multiple of it with no new best since the last one
        first, then = wide[f"at_{PATIENCE}"][name], wide[f"at_{PATIENCE + 100}"][name]
        print(f"runs a patience of {PATIENCE} could end before {BUDGET}, with no new best up "
              f"to {PATIENCE} or from there to {PATIENCE + 100}: "
              f"{int(((first == start) | (then == first)).sum())} of {len(start)}")
    stock = start - at["databallpy as shipped"]
    print(f"\ndataballpy as shipped: moves the frame on {(stock > 0).mean():.0%} of "
          f"{len(stock)} runs")
    ablated = [out / f"ablate_{int(f)}.parquet" for f in tune_on]
    if all(p.exists() for p in ablated):
        ablation(pd.concat([pd.read_parquet(p) for p in ablated], ignore_index=True), tuned)
    toy()
    if figure is not None:
        draw(figure, start, short, long, rs, curve, tune_on, name)


def ablation(rows: pd.DataFrame, tuned: pd.DataFrame) -> None:
    """The third stage's lines: the control against the default run by run, and each variant
    of ABLATION by its share of the best gain any tuned variant found, as the ranking reads
    them, and by its drop against the default's."""
    key = ["frame_id", "seed"]
    gain = (tuned["start"] - tuned[f"at_{BUDGET}"]).rename("gain")
    t = tuned[key + ["variant"]].join(gain)
    top = t[t["variant"].isin(TUNED)].groupby(key)["gain"].max()
    default = t[t["variant"] == DEFAULT].set_index(key)["gain"]
    mine = rows.assign(gain=rows["start"] - rows[f"at_{BUDGET}"]).pivot(
        index=key, columns="variant", values="gain")
    print(f"\n── one change put back, on the {mine.index.get_level_values(0).nunique()} frames "
          f"tuned on, {len(mine)} runs ──")
    same = np.isclose(mine[CONTROL], default.reindex(mine.index), rtol=0, atol=1e-9)
    print(f"{CONTROL}: the default's own score on {int(same.sum())} of {len(mine)} runs")
    print(f"the default: mean share of the best gain {(default / top)[top > 0].mean():.3f}")
    for name in ABLATION:
        if name == CONTROL:
            continue
        d = mine[name] - default.reindex(mine.index)
        frames = d.groupby(level=0).mean()
        print(f"{name}: mean share of the best gain {(mine[name] / top)[top > 0].mean():.3f}; "
              f"against the default, lower danger on {int((d > 1e-9).sum())} runs, higher on "
              f"{int((d < -1e-9).sum())}, the same on {int((d.abs() <= 1e-9).sum())}; its drop "
              f"minus the default's, median {d.median():+.3f} m², mean {d.mean():+.3f}, from "
              f"{d.min():+.3f} to {d.max():+.3f}; higher danger in the mean of a frame's seeds "
              f"on {int((frames < 0).sum())} of {len(frames)} frames")


def draw(path: Path, start: pd.Series, short: pd.Series, long: pd.Series, rs: pd.Series,
         curve: pd.Series, tune_on: np.ndarray, name: str) -> None:
    """The measure's data, looked at before its figures are read, for the variant `name`: each
    run's drop at the budget against the random search's and against its long run's, and the
    long run's curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    tuned = start.index.get_level_values(0).isin(tune_on)
    for ax, other, words in ((axes[0], rs, f"random search at {BUDGET}"),
                             (axes[1], long, f"annealing at {LONG}")):
        for mask, colour, label in ((tuned, "#1f77b4", "tuned on"), (~tuned, "#d62728",
                                                                     "not tuned on")):
            ax.scatter(other[mask], short[mask], s=14, color=colour, alpha=0.7, label=label)
        top = float(max(other.max(), short.max())) * 1.05
        ax.plot([0, top], [0, top], color="0.5", lw=0.8)
        ax.set(xlabel=f"drop in danger, m², {words}", ylabel=f"annealing at {BUDGET}, m²",
               xscale="symlog", yscale="symlog", xlim=(0, top), ylim=(0, top))
        ax.xaxis.get_major_locator().linthresh = ax.yaxis.get_major_locator().linthresh = 0.1
        ax.legend(frameon=False)
    axes[2].plot(curve.index, curve.to_numpy(), marker="o", color="0.2")
    axes[2].axvline(BUDGET, color="0.5", lw=0.8)
    axes[2].set(xscale="log", xlabel="proposals", ylim=(0, 1.02),
                ylabel=f"share of the drop at {LONG}, median")
    fig.suptitle(f"annealing: {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def timing(n: int) -> None:
    """How long `suggest` takes at its defaults on the sample's first `n` frames, in this
    process alone, the first one run once before the clock starts; a timing only with the
    machine free."""
    from trackviz import annealing
    from trackviz.scene import Scene
    scene = Scene.load(MATCH)
    frames = np.r_[sample(scene)][:n]
    annealing.suggest(scene.at(int(frames[0])), iterations=20)
    rows = []
    for f in frames:
        ctx = scene.at(int(f))
        t = time.perf_counter()
        s = annealing.suggest(ctx)
        took = time.perf_counter() - t
        scored = int(s.steps.groupby("iteration")["score"].first().notna().sum())
        rows.append((int(f), took, scored, 1e3 * took / (scored + 3)))
    d = pd.DataFrame(rows, columns=["frame_id", "seconds", "scored", "ms_a_score"])
    print(d.round(2).to_string(index=False))
    print(f"a suggestion of {annealing.ITERATIONS} proposals, {len(d)} frames: median "
          f"{d['seconds'].median():.2f} s, from {d['seconds'].min():.2f} to "
          f"{d['seconds'].max():.2f}; proposals scored, median {int(d['scored'].median())}; "
          f"{d['ms_a_score'].median():.1f} ms a score, the three of its values included")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--time", type=int, metavar="N")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.time:
        timing(args.time)
        return
    if args.report:
        report(args.out, args.figure)
        return
    from trackviz.scene import Scene
    tune_on, others = sample(Scene.load(MATCH))
    t = time.perf_counter()
    tuned = stage(args.out, "tune", tune_on, list(TUNED), args.jobs)
    picked = winners(tuned)
    (args.out / "chosen.json").write_text(json.dumps(
        {"picked": picked, "ranking": choose(tuned).round(4).to_dict()}))
    print(f"tuned in {time.perf_counter() - t:.0f} s; chosen: {picked[-1]}")
    t = time.perf_counter()
    stage(args.out, "read", np.r_[tune_on, others],
          [*picked, *REFERENCES, *(p + LONG_RUN for p in picked)], args.jobs)
    print(f"read in {time.perf_counter() - t:.0f} s")
    t = time.perf_counter()
    stage(args.out, "ablate", tune_on, list(ABLATION), args.jobs)
    print(f"ablated in {time.perf_counter() - t:.0f} s")


if __name__ == "__main__":
    main()
