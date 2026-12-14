"""accessible-space's expected pass completion (xC) refitted on every match and validated out of
match against its published parameters, on the passes of the pitch-control protocol.
Preregistered in accessible_space_passes.prereg.md, whose sha256 it prints as it runs.

The passes are pitch_control_passes.py's: a player possession ending in a pass, successful or not,
whose next player possession starts in the same period, not from a restart, at most GAP_S later,
labelled by whether the passing team got the ball. As the library's own validation does, a high
pass is left out (the model simulates ground passes; `high_pass`, the ball above 1.8 m), and so is
a pass whose passer or targeted team-mate (`player_targeted_id`) has no tracked position at its
frame. A pass runs from the ball's tracked position at the passer's last frame towards the targeted
team-mate's, the direction the passing-options layer draws, never towards where the ball ended,
which on a lost pass is where it was cut out.

The search is accessible_space/apps/validation.py's, run on this data without its download:
synthetic impossible passes balance each match's classes (`check_synthetic_pass`, ported here and
compared with the original pair by pair by `--pin`), candidates are drawn uniformly from its
PARAMETER_BOUNDS with the published parameters as candidate 0, and the log loss over real and
synthetic passes is the objective (Bischofberger & Baca 2026, section 5.3). The pass speed is the
fixed grid (`use_fixed_v0`), since an option drawn at a frame has no speed. Every candidate is
scored once on every match, so the leave-one-match-out folds choose among the same candidates, each
fold with the other matches' scores alone.

The simulation runs through the library's own `simulate_passes_chunked` on arrays built once per
match, which `--pin` shows gives get_expected_pass_completion's xC exactly.

Run, in this order:
    python docs/research/checks/accessible_space_passes.py --pin
    python docs/research/checks/accessible_space_passes.py --figure passes.png
    python docs/research/checks/accessible_space_passes.py --search 25000 --jobs 20
    python docs/research/checks/accessible_space_passes.py --search 1000 --jobs 20 --shuffled
    python docs/research/checks/accessible_space_passes.py --report
"""
import argparse
import ast
import hashlib
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from accessible_space import get_expected_pass_completion
from accessible_space.core import clip_simulation_result_to_pitch, simulate_passes_chunked
from accessible_space.interface import (_DEFAULT_N_V0_FOR_XC, _DEFAULT_USE_POSS_FOR_XC,
                                        _DEFAULT_V0_MAX_FOR_XC, _DEFAULT_V0_MIN_FOR_XC,
                                        transform_into_arrays)
from das_xg import ece
from joblib import Parallel, delayed, parallel_config
from scipy.special import expit
from scipy.stats import mannwhitneyu, spearmanr

from trackviz import cache, style
from trackviz.config import cache_dir
from trackviz.io import skillcorner as sc
from trackviz.pitch_control import velocities
from trackviz.xg import logistic

SHEET = Path(__file__).with_name("accessible_space_passes.prereg.md")
GAP_S = 10.0
OUTCOMES = ("successful", "unsuccessful")
EVENTS = ["event_id", "event_type", "period", "team_id", "player_id", "frame_start", "frame_end",
          "end_type", "pass_outcome", "game_interruption_before", "player_targeted_id",
          "high_pass", "targeted_passing_option_event_id", "xpass_completion"]
# validation.py:68-99 in accessible-space 2.1.1, with use_fixed_v0 and exclude_passer held at True
BOUNDS = {"pass_start_location_offset": [-3, 3], "time_offset_ball": [-3, 3],
          "radial_gridsize": [3, 7], "b0": [-5, 5], "b1": [-200, 0], "player_velocity": [5, 40],
          "keep_inertial_velocity": [True], "use_max": [False, True], "v_max": [5, 40],
          "a_max": [5, 20], "inertial_seconds": [0.0, 1.5], "tol_distance": [0, 15],
          "use_approx_two_point": [False, True], "v0_prob_aggregation_mode": ["mean", "max"],
          "normalize": [False, True], "respect_offside": [False, True],
          "use_efficient_sigmoid": [False, True], "factor": [0.0001, 3], "factor2": [-2, 2],
          "exclude_passer": [True], "use_poss": [False, True], "use_fixed_v0": [True],
          "v0_min": [1, 49.999], "v0_max": [50, 70], "n_v0": [15, 30]}
# add_synthetic_passes and check_synthetic_pass (validation.py:593-724): a pass at 10 m/s from an
# attacker to an opponent moving under 4 m/s, at least 15 m and 0.5 s long, that no other attacker
# can reach at 10 m/s nor starts within 7.5 m of
SYN_V0, SYN_RECEIVER_V, SYN_MIN_S, SYN_MIN_M, SYN_ORIGIN_M, SYN_PLAYER_V = 10, 4, 0.5, 15, 7.5, 10
SEED = 1221871                      # validation.py:36
CHUNK = 10                          # passes per simulation chunk: the xC of 150, faster in parallel
BATCH = 25                          # candidates per task and per file
EPS = 1e-15                         # the log loss clips the forecast, as scikit-learn's does
N_BOOT = 1000


# ── the passes ──────────────────────────────────────────────────────────────────────────────────

def direction(match, period: np.ndarray, team: np.ndarray) -> np.ndarray:
    """+1 where the team attacks towards +x in that period, -1 where it attacks towards -x."""
    home = np.array([1.0 if match.play_direction[int(p) - 1] == "left_to_right" else -1.0
                     for p in period])
    return np.where(np.asarray(team) == "home", home, -home)


def passes(match_id: int) -> pd.DataFrame:
    """Every pass of one match: why it is left out ("" when kept), its frame, passer and team, the
    label, the ball's tracked position and the targeted team-mate's, and the provider's xPass."""
    match = sc.read_match(match_id)
    ev = sc.read_events(match_id, columns=EVENTS)
    xpass = ev[ev.event_type == "passing_option"].set_index("event_id").xpass_completion
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start", kind="stable")
    nxt = pp.shift(-1)
    is_pass = (pp.end_type == "pass").to_numpy()
    pp, nxt = pp[is_pass], nxt[is_pass]
    at = cache.load(match_id, columns=["frame_id", "player_id", "x", "y"]).set_index(
        ["frame_id", "player_id"])
    ball = cache.load(match_id, "frames", columns=["frame_id", "ball_x", "ball_y"]).set_index(
        "frame_id")
    frame = pp.frame_end.to_numpy(int)
    target = pp.player_targeted_id.fillna(-1).astype(int).to_numpy()
    passer = pp.player_id.astype(int).to_numpy()
    tracked = lambda who: pd.MultiIndex.from_arrays([frame, who]).isin(at.index)  # noqa: E731
    left_out = np.select(
        [~pp.pass_outcome.isin(OUTCOMES).to_numpy(), (nxt.period != pp.period).to_numpy(),
         nxt.game_interruption_before.notna().to_numpy(),
         ((nxt.frame_start - pp.frame_end) / sc.FPS > GAP_S).to_numpy(),
         pp.high_pass.fillna(False).astype(bool).to_numpy(), target < 0, ~tracked(passer),
         ~tracked(target)],
        ["pass_outcome neither successful nor unsuccessful", "no next possession in the period",
         "next possession from a restart", f"next possession more than {GAP_S:.0f} s later",
         "a high pass", "no targeted team-mate", "passer not tracked at the frame",
         "targeted team-mate not tracked at the frame"], default="")
    side = {v: k for k, v in match.team_ids.items()}
    team = pp.team_id.map(side).to_numpy()
    end = at.reindex(pd.MultiIndex.from_arrays([frame, target]))
    return pd.DataFrame({
        "match_id": match_id, "frame_id": frame, "period": pp.period.to_numpy(int),
        "player_id": passer, "team": team, "received": (nxt.team_id == pp.team_id).to_numpy(),
        "x0": ball.ball_x.reindex(frame).to_numpy(float),
        "y0": ball.ball_y.reindex(frame).to_numpy(float),
        "x1": end.x.to_numpy(float), "y1": end.y.to_numpy(float),
        "xpass": pp.targeted_passing_option_event_id.map(xpass).to_numpy(float),
        "direction": direction(match, pp.period.to_numpy(), team), "synthetic": False,
        "left_out": left_out})


def frame_players(match_id: int, frames: np.ndarray) -> pd.DataFrame:
    """The players at those frames, with the velocities a model reads and their speed."""
    pl = cache.load(match_id, columns=["frame_id", "period", "player_id", "team", "x", "y", "vx",
                                       "vy", "vx_causal", "vy_causal"])
    pl = pl[pl.frame_id.isin(frames)].reset_index(drop=True)
    vx, vy = velocities(pl, causal=True)
    return pd.DataFrame({"frame_id": pl.frame_id.to_numpy(), "period": pl.period.to_numpy(),
                         "player_id": pl.player_id.to_numpy(int), "team": pl.team.astype(str),
                         "x": pl.x.to_numpy(float), "y": pl.y.to_numpy(float), "vx": vx, "vy": vy,
                         "speed": np.hypot(vx, vy)})


# ── synthetic impossible passes ─────────────────────────────────────────────────────────────────

def impossible(att: np.ndarray, opp: np.ndarray, opp_speed: np.ndarray) -> np.ndarray:
    """(A, D) whether the pass from each attacker (A, 2) to each opponent (D, 2) is impossible by
    check_synthetic_pass: the opponent slow enough to control it, the pass long enough, and no other
    attacker able to reach its end in time, starting near its origin or intercepting it."""
    length = np.linalg.norm(opp[None] - att[:, None], axis=-1)                    # (A, D)
    duration = length / SYN_V0
    ok = (opp_speed[None] <= SYN_RECEIVER_V) & (duration >= SYN_MIN_S) & (length >= SYN_MIN_M)
    to_end = np.linalg.norm(att[:, None, None] - opp[None, None], axis=-1)        # (A other, 1, D)
    to_end = np.broadcast_to(to_end.transpose(1, 0, 2), (len(att), len(att), len(opp)))
    to_origin = np.linalg.norm(att[None] - att[:, None], axis=-1)[:, :, None]     # (A, A other, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = to_end / duration[:, None, :] < SYN_PLAYER_V
    blocked = reach | (to_origin < SYN_ORIGIN_M) | _intercepts(att, opp, duration)
    blocked[np.arange(len(att)), np.arange(len(att))] = False                     # the passer
    return ok & ~blocked.any(axis=1)


def _intercepts(att: np.ndarray, opp: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """(A, A other, D) can_intercept for the ball from attacker a to opponent d and another
    attacker q, as written (validation.py:596-648). With player and ball both at 10 m/s, its
    quadratic's A is 0 only on paper: 10 cos(angle) and 10 sin(angle) leave ±1e-14, and where that
    is above 0 the original counts a ball coming at the other attacker as intercepted. The angle,
    its sine and cosine and every product are taken as the original takes them, so the port keeps
    that rounding too."""
    trig = np.vectorize(math.atan2)(opp[None, :, 1] - att[:, None, 1],
                                    opp[None, :, 0] - att[:, None, 0])           # (A, D)
    vx = SYN_V0 * np.vectorize(math.cos)(trig)[:, None]                           # (A, 1, D)
    vy = SYN_V0 * np.vectorize(math.sin)(trig)[:, None]
    rx = (att[:, 0][:, None] - att[:, 0][None])[..., None]                        # (A, A other, 1)
    ry = (att[:, 1][:, None] - att[:, 1][None])[..., None]
    C = rx ** 2 + ry ** 2
    B = 2 * (rx * vx + ry * vy)
    A = SYN_PLAYER_V ** 2 - (vx ** 2 + vy ** 2)
    disc = B ** 2 + 4 * A * C
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.where(disc >= 0, disc, np.nan))
        t1, t2 = (B - root) / (2 * A), (B + root) / (2 * A)
    d = duration[:, None, :]
    hit = (t1 >= 0) | ((t2 >= 0) & (t1 < d) & (t2 < d))
    return (A > 0) & (disc >= 0) & hit


def synthetic(match_id: int, kept: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """As many impossible passes as the match's received passes outnumber its lost ones, drawn as
    add_synthetic_passes draws them: the real passes in a seeded shuffle, each team in turn as the
    attacker, every attacker to every opponent in the tracking's order, until there are enough."""
    need = int(2 * kept.received.sum() - len(kept))
    match, rows = sc.read_match(match_id), []
    order = np.random.default_rng([SEED, match_id]).permutation(len(kept))
    by_frame = dict(tuple(players.groupby("frame_id", sort=False)))
    for i in order:
        if len(rows) >= need:
            break
        p, f = kept.iloc[i], by_frame[kept.frame_id.iat[i]]
        for team, other in (("home", "away"), ("away", "home")):
            a, d = f[f.team == team], f[f.team == other]
            ok = impossible(a[["x", "y"]].to_numpy(), d[["x", "y"]].to_numpy(),
                            d.speed.to_numpy())
            for ia, id_ in zip(*np.nonzero(ok)):
                rows.append({"match_id": match_id, "frame_id": p.frame_id, "period": p.period,
                             "player_id": int(a.player_id.iat[ia]), "team": team,
                             "received": False, "x0": a.x.iat[ia], "y0": a.y.iat[ia],
                             "x1": d.x.iat[id_], "y1": d.y.iat[id_], "xpass": np.nan,
                             "direction": direction(match, [p.period], [team])[0],
                             "synthetic": True, "left_out": ""})
                if len(rows) >= need:
                    break
            if len(rows) >= need:
                break
    return pd.DataFrame(rows)


# ── xC through the library's simulation ─────────────────────────────────────────────────────────

def arrays(match, events: pd.DataFrame, players: pd.DataFrame) -> dict:
    """What get_expected_pass_completion builds before it simulates (interface.py:648-721), once:
    each pass's frame of players, the ball at its start, its team and passer, the direction of
    attack and its angle."""
    ball = pd.DataFrame({"frame_id": events.frame_id.unique(), "player_id": "ball", "team": None,
                         "x": 0.0, "y": 0.0, "vx": np.nan, "vy": np.nan})
    long = pd.concat([players.assign(player_id=players.player_id.astype(object)), ball],
                     ignore_index=True).assign(team_in_possession="home")
    pos, _, ids, teams, _, f2i, _ = transform_into_arrays(
        long, frame_col="frame_id", player_col="player_id", ball_player_id="ball", team_col="team",
        x_col="x", y_col="y", vx_col="vx", vy_col="vy", controlling_team_col="team_in_possession")
    half_l, half_w = match.pitch_length / 2, match.pitch_width / 2
    dx, dy = (events.x1 - events.x0).to_numpy(), (events.y1 - events.y0).to_numpy()
    return {"pos": pos[[f2i[f] for f in events.frame_id]],
            "ball": events[["x0", "y0"]].to_numpy(float), "players": ids,
            "teams": np.asarray(teams), "passer_teams": events.team.to_numpy(),
            "passers": events.player_id.to_numpy(), "direction": events.direction.to_numpy(float),
            "phi": np.arctan2(dy, dx)[:, None], "length": np.hypot(dx, dy),
            "xpass": events.xpass.to_numpy(float),
            "box": dict(x_pitch_min=-half_l, x_pitch_max=half_l, y_pitch_min=-half_w,
                        y_pitch_max=half_w)}


PER_PASS = ("pos", "ball", "passer_teams", "passers", "direction", "phi", "length", "xpass")


def rows_of(a: dict, keep: np.ndarray) -> dict:
    """`arrays` for the passes `keep` selects."""
    return {k: (v[keep] if k in PER_PASS else v) for k, v in a.items()}


def xc(a: dict, params: dict) -> np.ndarray:
    """xC as get_expected_pass_completion gives it with the fixed speed grid and the pass clipped
    to the pitch (interface.py:708-783), from `arrays`."""
    q = dict(params)
    use_poss = q.pop("use_poss", _DEFAULT_USE_POSS_FOR_XC)
    lo, hi = q.pop("v0_min", _DEFAULT_V0_MIN_FOR_XC), q.pop("v0_max", _DEFAULT_V0_MAX_FOR_XC)
    v0 = np.linspace(lo, hi, round(q.pop("n_v0", _DEFAULT_N_V0_FOR_XC)))[None].repeat(
        len(a["phi"]), 0)
    q.pop("use_fixed_v0", None)
    field = "attack_cum_poss" if use_poss else "attack_cum_prob"
    sim = simulate_passes_chunked(
        a["pos"], a["ball"], a["phi"], v0, a["passer_teams"], a["teams"], a["players"],
        passers=a["passers"], exclude_passer=q.pop("exclude_passer", True),
        respect_offside=q.pop("respect_offside", False), playing_direction=a["direction"],
        use_progress_bar=False, fields_to_return=[field], chunk_size=CHUNK, **a["box"], **q)
    out = getattr(clip_simulation_result_to_pitch(sim, **a["box"]), field)[:, 0, :]
    last = out.shape[1] - 1 - np.argmax(~np.isnan(out[:, ::-1]), axis=1)
    # float64: the simulation's float32 rounds 1 - EPS to 1, which leaves a log loss of 0 * log 0
    return np.clip(out[np.arange(len(out)), last], 0, 1).astype(float)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each forecast's log loss, clipped to [EPS, 1 - EPS] as scikit-learn's classic default."""
    q = np.clip(p, EPS, 1 - EPS)
    return -np.where(y == 1, np.log(q), np.log1p(-q))


def candidate(k: int) -> dict:
    """The published parameters for k = 0, else draw k from BOUNDS as _choose_random_parameters
    does, seeded by k so that any worker draws the same candidate."""
    if k == 0:
        return {}
    rng, out = np.random.default_rng([SEED, k]), {}
    for name, b in BOUNDS.items():
        if isinstance(b[0], bool):
            out[name] = bool(rng.choice([b[0], b[-1]]))
        elif isinstance(b[0], str):
            out[name] = str(rng.choice(b))
        else:
            out[name] = float(rng.uniform(b[0], b[-1]))
    return out


# ── the search ──────────────────────────────────────────────────────────────────────────────────

def build_inputs(path: Path) -> None:
    """Every match's kept passes and synthetic passes, their arrays and both labels, once."""
    data = []
    for m in sc.match_ids():
        p = passes(m)
        kept = p[p.left_out == ""].reset_index(drop=True)
        players = frame_players(m, kept.frame_id.unique())
        events = pd.concat([kept, synthetic(m, kept, players)], ignore_index=True)
        label = events.received.to_numpy(float)
        shuffled = label.copy()
        real = ~events.synthetic.to_numpy()
        shuffled[real] = np.random.default_rng([SEED, m, 1]).permutation(label[real])
        data.append((m, arrays(sc.read_match(m), events, players), label, shuffled, real))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def _inputs(path: str) -> list:
    """What build_inputs wrote, read once per batch: a worker gets no state across tasks."""
    with open(path, "rb") as f:
        return pickle.load(f)


def _batch(path: str, ks: list[int], shuffled: bool) -> pd.DataFrame:
    """Each candidate's sums over each match: count, log loss and Brier, real and synthetic."""
    rows, data = [], _inputs(path)
    for k in ks:
        params = candidate(k)
        for m, a, label, mixed, real in data:
            y = mixed if shuffled else label
            t0 = time.process_time()
            p = xc(a, params)
            ll, br = log_loss(p, y), (p - y) ** 2
            rows.append({"k": k, "match_id": m, "n_real": int(real.sum()),
                         "ll_real": ll[real].sum(), "br_real": br[real].sum(),
                         "n_synth": int((~real).sum()),
                         "ll_synth": ll[~real].sum(), "br_synth": br[~real].sum(),
                         "cpu_s": time.process_time() - t0})
    return pd.DataFrame(rows)


ROOT = [cache_dir() / "xc_search"]       # --out moves it, so a trial run stays apart


def out_dir(shuffled: bool) -> Path:
    return ROOT[0] / ("shuffled" if shuffled else "real")


def search(n: int, jobs: int, shuffled: bool, batch: int = BATCH) -> None:
    out = out_dir(shuffled)
    inputs = out.parent / "inputs.pkl"
    if not inputs.exists():
        t0 = time.perf_counter()
        build_inputs(inputs)
        print(f"inputs built in {time.perf_counter() - t0:.1f} s: {inputs}", flush=True)
    matches = len(_inputs(str(inputs)))
    todo = []
    for k0 in range(0, n, batch):
        f = out / f"batch_{k0:06d}.parquet"
        ks = list(range(k0, min(k0 + batch, n)))
        if not (f.exists() and len(pd.read_parquet(f, columns=["k"])) == len(ks) * matches):
            todo.append((f, ks))
    print(f"{n} candidates, {len(todo)} batches of {batch} to run, {jobs} workers", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator")(
            delayed(_batch)(str(inputs), ks, shuffled) for _, ks in todo)
        for i, ((f, _), df) in enumerate(zip(todo, results), 1):
            df.to_parquet(f.with_suffix(".tmp"), index=False)
            f.with_suffix(".tmp").replace(f)
            el = time.perf_counter() - t0
            print(f"batch {i}/{len(todo)} written, {el:.0f} s, about "
                  f"{el / i * (len(todo) - i) / 60:.0f} min to go", flush=True)


# ── the report ──────────────────────────────────────────────────────────────────────────────────

def select(scores: pd.DataFrame) -> tuple[dict, int]:
    """Each match's chosen candidate, the lowest log loss over real and synthetic passes of the
    other matches alone, and the one chosen on every match, which ships."""
    s = scores.assign(ll=scores.ll_real + scores.ll_synth, n=scores.n_real + scores.n_synth)
    ll = s.pivot(index="k", columns="match_id", values="ll")
    n = s.pivot(index="k", columns="match_id", values="n")
    ll = ll[np.isfinite(ll).all(axis=1)]           # complete and finite: NaN xC is left out
    total_ll, total_n = ll.sum(axis=1), n.loc[ll.index].sum(axis=1)
    chosen = {}
    for m in ll.columns:
        fold = (total_ll - ll[m]) / (total_n - n.loc[ll.index, m])   # the held-out match removed
        chosen[m] = int(fold.idxmin())
    return chosen, int((total_ll / total_n).idxmin())


def scores_of(p: np.ndarray, y: np.ndarray, base: np.ndarray) -> dict:
    brier = float(np.mean((p - y) ** 2))
    got = y.astype(bool)
    auc = mannwhitneyu(p[got], p[~got]).statistic / (got.sum() * (~got).sum())
    return {"Brier": brier, "BSS": 1 - brier / float(np.mean((base - y) ** 2)), "AUC": auc,
            "ECE": ece(p, y)}


def forecasts(chosen: dict, shuffled: bool) -> pd.DataFrame:
    """Every real pass with its label, the out-of-fold refit's xC, the published parameters' xC,
    the out-of-fold base rate, the pass length and the provider's xPass."""
    data = _inputs(str(out_dir(False).parent / "inputs.pkl"))
    parts = []
    for m, a, label, mixed, real in data:
        sub = rows_of(a, real)
        others = np.concatenate([(d[3] if shuffled else d[2])[d[4]] for d in data if d[0] != m])
        parts.append(pd.DataFrame({"match_id": m, "y": (mixed if shuffled else label)[real],
                                   "refit": xc(sub, candidate(chosen[m])),
                                   "published": xc(sub, {}), "base": others.mean(),
                                   "length": sub["length"], "xpass": sub["xpass"]}))
    return pd.concat(parts, ignore_index=True)


def report(dry: bool = False) -> None:
    real = pd.concat(map(pd.read_parquet, sorted(out_dir(False).glob("batch_*.parquet"))))
    chosen, shipped = select(real)
    print(f"{real.k.nunique()} candidates scored on {real.match_id.nunique()} matches; each fold "
          "chose with its own match's scores removed from the sums it minimised")
    print(f"chosen per fold: {sorted(set(chosen.values()))}; shipped: candidate {shipped} "
          f"{candidate(shipped)}")
    df = forecasts(chosen, shuffled=False)
    if dry:
        finite = np.isfinite(df[["refit", "published", "base"]].to_numpy()).all()
        lines = controls(df, quiet=True)
        print(f"dry run: {len(df)} real passes forecast out of match, all finite: {finite}; "
              f"{lines} control lines computed; no score printed")
        return
    names = ["refit", "published", "base"]
    rng = np.random.default_rng(SEED)
    rows = {m: np.flatnonzero((df.match_id == m).to_numpy()) for m in df.match_id.unique()}
    boot = {n: [] for n in names}
    diff = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[m] for m in rng.choice(list(rows), len(rows))])
        d = df.iloc[idx]
        for n in names:
            boot[n].append(scores_of(d[n].to_numpy(), d.y.to_numpy(), d.base.to_numpy()))
        diff.append(boot["refit"][-1]["Brier"] - boot["published"][-1]["Brier"])
    print(f"\n{len(df)} real passes, base rate {df.y.mean():.3f}\n")
    print("| xC | Brier | BSS [95%] | AUC [95%] | ECE |\n|---|---:|---:|---:|---:|")
    for n in names:
        s = scores_of(df[n].to_numpy(), df.y.to_numpy(), df.base.to_numpy())
        b = pd.DataFrame(boot[n])
        lo, hi = np.percentile(b.BSS, [2.5, 97.5])
        alo, ahi = np.nanpercentile(b.AUC, [2.5, 97.5])
        print(f"| {n} | {s['Brier']:.4f} | {s['BSS']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{s['AUC']:.3f} [{alo:.3f}, {ahi:.3f}] | {s['ECE']:.4f} |")
    lo, hi = np.percentile(diff, [2.5, 97.5])
    gap = np.mean((df.refit - df.y) ** 2) - np.mean((df.published - df.y) ** 2)
    print(f"\nBrier, refit minus published: {gap:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    controls(df)


def interval(df: pd.DataFrame, col: str, metric: str) -> tuple[float, float]:
    """A forecast's score, 95% interval over the report's N_BOOT resamples of matches, drawn from
    the same seed in the same match order."""
    rng = np.random.default_rng(SEED)
    rows = {m: np.flatnonzero((df.match_id == m).to_numpy()) for m in df.match_id.unique()}
    values = []
    for _ in range(N_BOOT):
        d = df.iloc[np.concatenate([rows[m] for m in rng.choice(list(rows), len(rows))])]
        values.append(scores_of(d[col].to_numpy(), d.y.to_numpy(), d.base.to_numpy())[metric])
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def controls(df: pd.DataFrame, quiet: bool = False) -> int:
    """The pass length alone out of match, the shuffled-label search, and the provider's xPass;
    `quiet` computes them and prints nothing. Returns how many lines it has."""
    lines = []
    p = np.empty(len(df))
    for m in df.match_id.unique():
        test = (df.match_id == m).to_numpy()
        x = df.length.to_numpy()
        mu, sd = x[~test].mean(), x[~test].std()
        b = logistic(((x[~test] - mu) / sd)[:, None], df.y.to_numpy()[~test], l2=1.0)
        p[test] = expit(b[0] + b[1] * (x[test] - mu) / sd)
    s = scores_of(p, df.y.to_numpy(), df.base.to_numpy())
    lines.append(f"pass length alone: BSS {s['BSS']:+.3f}, AUC {s['AUC']:.3f}")
    files = sorted(out_dir(True).glob("batch_*.parquet"))
    if files:
        chosen, _ = select(pd.concat(map(pd.read_parquet, files)))
        sh = forecasts(chosen, shuffled=True)
        s = scores_of(sh.refit.to_numpy(), sh.y.to_numpy(), sh.base.to_numpy())
        lo, hi = interval(sh, "refit", "BSS")
        lines.append(f"shuffled labels, chosen on them and scored on them: BSS {s['BSS']:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}], {'a leak' if lo > 0 else 'chance'}")
    has = df.xpass.notna().to_numpy()
    d = df[has]
    s = scores_of(d.xpass.to_numpy(), d.y.to_numpy(), d.base.to_numpy())
    rho = spearmanr(d.refit, d.xpass).statistic
    lines.append(f"reference, the provider's xPass at the pass on the {has.sum()} passes that "
                 f"carry it: BSS {s['BSS']:+.3f}, AUC {s['AUC']:.3f}, ECE {s['ECE']:.4f}; "
                 f"Spearman with the refit xC {rho:.3f}")
    if not quiet:
        print("\n".join(lines))
    return len(lines)


def pin() -> None:
    """The port and the speed-up against the library on real frames: the synthetic predicate pair
    by pair against check_synthetic_pass, run from its own source, and xC against
    get_expected_pass_completion for the published parameters and five drawn ones."""
    import accessible_space.apps as apps
    src = (Path(apps.__file__).parent / "validation.py").read_text()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "check_synthetic_pass")
    ns = {"math": math}
    exec(compile(ast.Module([fn], []), "validation.py", "exec"), ns)
    pairs = mismatches = 0
    for m in sc.match_ids()[:3]:
        p = passes(m)
        kept = p[p.left_out == ""].reset_index(drop=True)
        players = frame_players(m, kept.frame_id.unique()[:40])
        for fid, f in players.groupby("frame_id"):
            for team, other in (("home", "away"), ("away", "home")):
                a, d = f[f.team == team], f[f.team == other]
                ours = impossible(a[["x", "y"]].to_numpy(), d[["x", "y"]].to_numpy(),
                                  d.speed.to_numpy())
                tracking = f.rename(columns={"team": "team_id"})
                for ia in range(len(a)):
                    for id_ in range(len(d)):
                        ref = ns["check_synthetic_pass"](
                            {"coordinates_x": a.x.iat[ia], "coordinates_y": a.y.iat[ia],
                             "end_coordinates_x": d.x.iat[id_], "end_coordinates_y": d.y.iat[id_],
                             "v0": SYN_V0, "team_id": team, "player_id": a.player_id.iat[ia]},
                            tracking, v_receiver=d.speed.iat[id_])
                        pairs += 1
                        mismatches += bool(ref) != bool(ours[ia, id_])
    print(f"synthetic passes: {pairs} attacker-opponent pairs, {mismatches} disagree with "
          "check_synthetic_pass")
    for m in sc.match_ids()[:3]:
        match = sc.read_match(m)
        p = passes(m)
        kept = p[p.left_out == ""].reset_index(drop=True)
        players = frame_players(m, kept.frame_id.unique())
        a = arrays(match, kept, players)
        ball = pd.DataFrame({"frame_id": kept.frame_id.unique(), "player_id": "ball", "team": None,
                             "x": 0.0, "y": 0.0, "vx": np.nan, "vy": np.nan})
        long = pd.concat([players.assign(player_id=players.player_id.astype(object)), ball],
                         ignore_index=True).merge(
            kept[["frame_id", "direction"]].drop_duplicates("frame_id"), on="frame_id")
        worst = 0.0
        for k in range(6):
            ref = get_expected_pass_completion(
                kept, long, event_frame_col="frame_id", event_player_col="player_id",
                event_team_col="team", event_start_x_col="x0", event_start_y_col="y0",
                event_end_x_col="x1", event_end_y_col="y1", tracking_frame_col="frame_id",
                tracking_player_col="player_id", tracking_team_col="team",
                tracking_period_col="period", tracking_attacking_direction_col="direction",
                infer_attacking_direction=False, use_progress_bar=False, **a["box"],
                **candidate(k)).xc
            worst = max(worst, float(np.nanmax(np.abs(xc(a, candidate(k)) - np.asarray(ref)))))
        print(f"match {m}: {len(kept)} passes, largest |xC - library's| over 6 candidates "
              f"{worst:.2e}")


def figure(path: str) -> None:
    """The kept passes' length and angle against the attack by whether the team kept the ball, and
    the synthetic passes per match, before any score."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = pd.concat([passes(m) for m in sc.match_ids()], ignore_index=True)
    k = p[p.left_out == ""]
    print(f"{len(p)} passes in {p.match_id.nunique()} matches")
    for reason, n in p.left_out[p.left_out != ""].value_counts().items():
        print(f"  left out, {reason}: {n}")
    print(f"kept {len(k)}, {int(k.received.sum())} kept by the passing team "
          f"({k.received.mean():.3f}); synthetic to balance {int(2 * k.received.sum() - len(k))}")
    length = np.hypot(k.x1 - k.x0, k.y1 - k.y0)
    forward = np.degrees(np.arctan2(k.y1 - k.y0, (k.x1 - k.x0) * k.direction))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    colours = style.PRESETS["trackviz"]
    for got, c in ((True, style.GREYS[400]), (False, colours["danger"])):
        sel = k.received.to_numpy() == got
        lab = "kept the ball" if got else "lost it"
        ax[0].hist(length[sel], bins=60, range=(0, 70), color=c, alpha=0.7, density=True, label=lab)
        ax[1].hist(forward[sel], bins=72, range=(-180, 180), color=c, alpha=0.7, density=True,
                   label=lab)
    ax[0].set(title="pass length to the targeted team-mate (m)")
    ax[1].set(title="angle against the attack (deg, 0 = straight at goal)")
    for a in ax[:2]:
        a.legend()
    g = k.groupby("match_id").received
    ax[2].bar(range(g.ngroups), (2 * g.sum() - g.size()).to_numpy(), color=colours["focus"])
    ax[2].set(title="synthetic passes per match", xlabel="match")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description="accessible-space's xC refitted out of match.")
    parser.add_argument("--pin", action="store_true", help="compare the port and the speed-up")
    parser.add_argument("--figure", help="draw the kept passes to this file")
    parser.add_argument("--search", type=int, help="score candidates 0 to N-1 on every match")
    parser.add_argument("--shuffled", action="store_true", help="the shuffled-label control")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--report", action="store_true", help="the preregistered measure")
    parser.add_argument("--dry", action="store_true", help="run the report and print no score")
    parser.add_argument("--out", help="where the search writes, instead of the data's derived/")
    parser.add_argument("--batch", type=int, default=BATCH, help="candidates per task and file")
    args = parser.parse_args()
    print(f"sheet {SHEET.name} sha256 {hashlib.sha256(SHEET.read_bytes()).hexdigest()}")
    if args.out:
        ROOT[0] = Path(args.out)
    if args.pin:
        pin()
    if args.figure:
        figure(args.figure)
    if args.search:
        search(args.search, args.jobs, args.shuffled, args.batch)
    if args.report:
        report(dry=args.dry)


if __name__ == "__main__":
    main()
