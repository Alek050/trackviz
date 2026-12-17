"""Who marks whom, frame by frame: the hidden Markov model that Franks, Miller, Bornn & Goldsberry
(2015, "Characterizing the spatial structure of defensive skill in professional basketball", The
Annals of Applied Statistics 9(1), section 2) built for man-to-man defence, fitted here on football.

A defender marking attacker k stands, on average, at a fixed mix of three points: the attacker, the
ball and the centre of the goal line he defends, gamma_o O_k + gamma_b B + gamma_g G with the three
weights summing to 1, the goal standing where the paper has the hoop. His position is normal about
that spot, sigma metres each way, and whom he marks is a hidden state that stays from one frame to
the next with probability rho and otherwise moves to any other attacker alike. Each defender runs
his own chain, so two can mark one attacker, the paper's double teams. Goalkeepers mark no one and
no one marks them, as Groom et al. (2026) leave them out of their corners' model.

`forward_backward` gives each defender's posterior over the attackers at every frame of a stretch of
play, the certainty the paper draws as each link's darkness (its Fig. 2). A stretch is a run of
consecutive tracked frames inside one phase of play, with the same players on the pitch, so a
posterior never reaches across a stoppage. The weights, sigma and the chance of staying are the
paper's EM on the organised defence of the matches, preregistered
(docs/research/checks/marking.prereg.md, measured by marking.py beside it): refitted on the matches
present where rebuild.py has run and the fit reads marking (`trackviz.refits`), and the fit the
package ships where it has not (`fitted`). The chance of staying is kept per second, so another
frame rate reads it right.

`Marking` draws it: a lane from each defender to each attacker he marks with a certainty of
`floor` or more, as solid as that certainty, in the provider's organised defence, the frames the
model was fitted on, unless asked for every phase. On a moved frame the certainty is the frame's
own, with no stretch around it, since the frames around it were not moved.

    out = layers.run(layers.get("marking"), scene.at(28183))
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import refits
from .block import keepers
from .io.skillcorner import Root
from .layers import Context, Layer, PerPair, register

if TYPE_CHECKING:
    from .scene import Scene

# the shipped fit: the weights of the attacker, the ball and the goal, sigma in metres, and the
# chance of staying per frame at the 10 fps the fit read, from marking.prereg.md's measure on the
# release the package was built on, printed to these digits
GAMMA, SIGMA_M, RHO_10FPS = (0.7911, 0.1111, 0.0978), 4.101, 0.99333
DIGITS = (4, 3, 5)
BLOCKS = ("low_block", "medium_block", "high_block")
# the shipped floor: the largest at which the lanes drawn hold 95% of a defender's certainty on 95%
# of the defender-frames (docs/research/checks/lane_floors.py)
FLOOR = 0.1
KEY = {"100% sure": 1.0, "50% sure": 0.5}


@dataclass(frozen=True, eq=False)
class Stretch:
    """Consecutive tracked frames of one phase, as the model reads them.

    frames     frame ids, (T,)
    defenders  the defending team's outfield players' ids, (J,), and `d` their positions (T, J, 2)
    attackers  the other team's outfield players' ids, (K,), and `o` their positions (T, K, 2)
    ball       the ball's position, (T, 2)
    goal       the centre of the goal line the defenders defend, (2,)
    """

    frames: np.ndarray
    defenders: np.ndarray
    attackers: np.ndarray
    d: np.ndarray
    o: np.ndarray
    ball: np.ndarray
    goal: np.ndarray


def goal(scene: Scene, defending: str, period: int) -> np.ndarray:
    """(2,) the centre of the goal line `defending` ("home" or "away") defends in `period`: the
    left one when that team attacks to the right."""
    home_right = scene.match.play_direction[int(period) - 1] == "left_to_right"
    side = -1.0 if (defending == "home") == home_right else 1.0
    return np.array([side * scene.match.pitch_length / 2, 0.0])


def stretches(scene: Scene, first: int, last: int, defending: str,
              keepers: Collection[int]) -> list[Stretch]:
    """The stretches from frame `first` to `last`, both included, with `defending` ("home" or
    "away") marking: the tracked frames split wherever a frame is missing or the outfield players
    on the pitch change, `keepers` left out of both teams."""
    rows = scene.between(first, last)
    rows = rows[~rows["player_id"].isin(set(keepers))].sort_values(["frame_id", "player_id"],
                                                                     kind="stable")
    if rows.empty:
        return []
    f = rows["frame_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    frames = f[starts]
    # a frame's line-up as the sum and the sum of squares of its ids: equal only for equal sets of
    # ten or so distinct ids in practice, and checked against the ids themselves below
    ids = rows["player_id"].to_numpy(np.int64)
    sig = np.c_[np.add.reduceat(ids, starts), np.add.reduceat(ids * ids, starts)]
    cut = np.r_[True, (np.diff(frames) != 1) | (sig[1:] != sig[:-1]).any(1)]
    bounds = np.r_[np.flatnonzero(cut), len(frames)]
    period = scene.frames.loc[frames, "period"].to_numpy()
    ball = scene.frames.loc[frames, ["ball_x", "ball_y"]].to_numpy(float)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        part = rows[(f >= frames[a]) & (f <= frames[b - 1])]
        xy = part.pivot(index="frame_id", columns="player_id", values=["x", "y"])
        if xy.isna().any().any():
            raise ValueError(f"frames {frames[a]} to {frames[b - 1]} do not carry one line-up")
        team = part.drop_duplicates("player_id").set_index("player_id")["team"]
        pos = np.stack([xy["x"].to_numpy(float), xy["y"].to_numpy(float)], -1)
        mine = (team.reindex(xy["x"].columns) == defending).to_numpy()
        out.append(Stretch(frames=frames[a:b], defenders=xy["x"].columns.to_numpy()[mine],
                           attackers=xy["x"].columns.to_numpy()[~mine], d=pos[:, mine],
                           o=pos[:, ~mine], ball=ball[a:b], goal=goal(scene, defending, period[a])))
    return out


def spots(o: np.ndarray, ball: np.ndarray, goal_xy: np.ndarray,
          gamma: tuple[float, float, float]) -> np.ndarray:
    """(T, K, 2) where a defender marking each attacker stands on average: the attackers' positions
    `o` (T, K, 2), the ball's (T, 2) and the goal's centre, (2,) or one per frame (T, 1, 2),
    weighed by `gamma`, (gamma_o, gamma_b, gamma_g) summing to 1."""
    g_o, g_b, g_g = gamma
    return g_o * o + g_b * ball[:, None] + g_g * np.asarray(goal_xy, float)


def log_emissions(d: np.ndarray, at: np.ndarray, sigma: float) -> np.ndarray:
    """(T, J, K) the log density of each defender's position `d` (T, J, 2) if he marks each
    attacker, normal about that attacker's spot `at` (T, K, 2), `sigma` metres each way."""
    d2 = np.square(d[:, :, None] - at[:, None]).sum(-1)
    return -d2 / (2 * sigma ** 2) - np.log(2 * np.pi * sigma ** 2)


def forward_backward(log_e: np.ndarray, rho: float,
                     valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each chain's posterior over its K states at every step, (T, B, K); the expected number of
    steps on which it stays, (B,); and its log-likelihood, (B,).

    `log_e` (T, B, K) holds B independent chains, each state kept with probability `rho` from one
    step to the next and left for each other state with (1 - rho) / (K - 1), all states equally
    likely at the first step. `valid` (T, B) is False on the steps that pad a chain shorter than T,
    which must carry a log_e of 0: there the chain only moves by its transitions, which changes
    neither its posteriors nor its likelihood, and its stays are not counted. The forward and
    backward passes are scaled at every step (Bishop 2006, section 13.2.4), so nothing underflows.
    """
    n, b, k = log_e.shape
    real = np.ones((n, b), bool) if valid is None else valid
    peak = log_e.max(-1, keepdims=True)
    e = np.exp(log_e - peak)
    keep, move = (rho, (1 - rho) / (k - 1)) if k > 1 else (1.0, 0.0)
    alpha, scale = np.empty_like(e), np.empty((n, b))
    a = e[0] / k
    for t in range(n):
        if t:
            a = e[t] * (keep * alpha[t - 1] + move * (1.0 - alpha[t - 1]))
        scale[t] = a.sum(-1)
        alpha[t] = a / scale[t][:, None]
    beta = np.ones_like(e)
    for t in range(n - 2, -1, -1):
        w = e[t + 1] * beta[t + 1]
        beta[t] = (keep * w + move * (w.sum(-1, keepdims=True) - w)) / scale[t + 1][:, None]
    stays = (alpha[:-1] * keep * e[1:] * beta[1:] / scale[1:, :, None]).sum(-1)
    loglik = ((np.log(scale) + peak[..., 0]) * real).sum(0)
    return alpha * beta, (stays * real[1:]).sum(0), loglik


def frame_only(ctx: Context, defending: str, gk: Collection[int]) -> Stretch:
    """The context's frame alone as a stretch, its players as they stand in it, moved or not."""
    p = ctx.players[~ctx.players["player_id"].isin(set(gk))].sort_values("player_id")
    mine = (p["team"] == defending).to_numpy()
    xy = p[["x", "y"]].to_numpy(float)[None]
    return Stretch(frames=np.array([int(ctx.frame["frame_id"])]),
                   defenders=p["player_id"].to_numpy()[mine],
                   attackers=p["player_id"].to_numpy()[~mine], d=xy[:, mine], o=xy[:, ~mine],
                   ball=ctx.frame[["ball_x", "ball_y"]].to_numpy(float)[None],
                   goal=goal(ctx.scene, defending, int(ctx.frame["period"])))


def fitted(root: Root = None) -> tuple[tuple[float, float, float], float, float]:
    """(gamma, sigma, rho at 10 fps): the refit on the matches present (`trackviz.refits`), or the
    shipped fit where there is none."""
    t = refits.read(refits.MARKING, root)
    if t is None:
        return GAMMA, SIGMA_M, RHO_10FPS
    r = t.iloc[0]
    return ((float(r["gamma_o"]), float(r["gamma_b"]), float(r["gamma_g"])), float(r["sigma_m"]),
            float(r["rho_10fps"]))


def published(gamma: tuple[float, float, float], sigma: float, rho: float) -> pd.DataFrame:
    """A fit as the package keeps it, one row: rounded to the digits its measure prints, DIGITS,
    with the goal's weight taking what the other two leave so the three still sum to 1."""
    g_o, g_b = round(gamma[0], DIGITS[0]), round(gamma[1], DIGITS[0])
    return pd.DataFrame({"gamma_o": [g_o], "gamma_b": [g_b],
                         "gamma_g": [round(1.0 - g_o - g_b, DIGITS[0])],
                         "sigma_m": [round(sigma, DIGITS[1])],
                         "rho_10fps": [round(rho, DIGITS[2])]})


@register
class Marking(Layer):
    """Who marks whom at the frame, as one PerPair: a lane from each defender to each attacker he
    marks with a certainty of `floor` or more, as solid as that certainty.

    floor       the smallest certainty drawn as a lane; None for the refitted floor, or the shipped
                FLOOR where there is none (`trackviz.refits.floor`)
    width       None to widen each lane with its certainty too, or one value in [0, 1] for all
    phases      the out-of-possession phase types it draws in, the provider's organised defence by
                default, the frames it was fitted on; None for every phase in play
    causal      the certainty from the stretch up to the frame alone, the forward pass, instead of
                the whole stretch
    gamma, sigma, stay_per_s  the model's weights of the attacker, the ball and the goal, its
                spread in metres and its chance of keeping a marking for a second; None for the
                fit (`fitted`)
    """

    name = "marking"
    citation = ("Franks, Miller, Bornn & Goldsberry 2015, Characterizing the spatial structure of "
                "defensive skill in professional basketball (The Annals of Applied Statistics "
                "9(1)), its who's-guarding-whom model fitted on these matches")
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_marking.py::test_forward_backward_equals_the_exact_sums_over_every_sequence",
    )

    def __init__(self, floor: float | None = None, width: float | None = None,
                 phases: Collection[str] | None = BLOCKS, causal: bool = False,
                 gamma: tuple[float, float, float] | None = None, sigma: float | None = None,
                 stay_per_s: float | None = None) -> None:
        fit_gamma, fit_sigma, fit_rho = fitted()
        gamma = fit_gamma if gamma is None else gamma
        if not np.isclose(sum(gamma), 1.0):
            raise ValueError(f"the weights of the attacker, the ball and the goal sum to 1, not "
                             f"{sum(gamma):g}")
        self.floor = refits.floor(self.name, FLOOR) if floor is None else floor
        self.width, self.causal = width, causal
        self.phases = None if phases is None else frozenset(phases)
        self.gamma = gamma
        self.sigma = fit_sigma if sigma is None else sigma
        self.stay_per_s = fit_rho ** 10 if stay_per_s is None else stay_per_s

    def credit(self) -> str:
        return "Marking by trackviz, a man-to-man model fitted on this tracking"

    def title(self, ctx: Context) -> str:
        r = self._phase(ctx)
        return r if isinstance(r, str) else "Who marks whom"

    def compute(self, ctx: Context) -> PerPair:
        empty = PerPair(pairs=pd.DataFrame({k: pd.Series(dtype=float)
                                            for k in ("from_id", "to_id", "value")}),
                        style="marking")
        r = self._phase(ctx)
        if isinstance(r, str):
            return empty
        phase, defending = r
        t, gk = int(ctx.frame["frame_id"]), keepers(ctx)
        if ctx.moved:
            s, i = frame_only(ctx, defending, gk), 0
        else:
            found = [s for s in stretches(ctx.scene, int(phase["frame_start"]),
                                          int(phase["frame_end"]), defending, gk)
                     if t in s.frames]
            if not found:
                return empty
            s = found[0]
            i = int(np.flatnonzero(s.frames == t)[0])
        if not len(s.attackers):
            return empty                        # nobody to mark: the model has no state to be in
        log_e = log_emissions(s.d, spots(s.o, s.ball, s.goal, self.gamma), self.sigma)
        sure = forward_backward(log_e[:i + 1] if self.causal else log_e, self._rho(ctx, s))[0][i]
        j, k = np.nonzero(sure >= self.floor)
        numbers = ctx.match.roster.set_index("player_id")["jersey_number"]
        pairs = pd.DataFrame({"from_id": s.defenders[j], "to_id": s.attackers[k],
                              "value": sure[j, k] if self.width is None else self.width,
                              "strength": sure[j, k], "Certainty": sure[j, k],
                              "Marker": [str(int(numbers[d])) for d in s.defenders[j]]})
        key = KEY if self.width is None else {}
        return PerPair(pairs=pairs, style="marking", table={"Certainty": ".0%", "Marker": ""},
                       key=key)

    def _phase(self, ctx: Context) -> tuple[pd.Series, str] | str:
        """The phase under way and the team marking in it, or why nothing is drawn, in words for
        the title."""
        if ctx.scene is None:
            raise ValueError("marking reads the phase under way: serve the frame from a "
                             "trackviz.scene.Scene")
        t, rows = int(ctx.frame["frame_id"]), ctx.scene.phase_rows
        if t >= len(rows) or rows[t] < 0:
            return "No marking while the ball is out of play"
        phase = ctx.scene.phases.iloc[rows[t]]
        kind = phase["team_out_of_possession_phase_type"]
        if self.phases is not None and kind not in self.phases:
            return "No marking outside an organised defence"
        on_home = phase["team_in_possession_id"] == ctx.match.team_ids["home"]
        return phase, "away" if on_home else "home"

    def _rho(self, ctx: Context, s: Stretch) -> float:
        """The chance of keeping a marking from one frame of the stretch to the next, from the
        chance per second and the clock between its frames."""
        if len(s.frames) < 2:
            return self.stay_per_s
        step = float(np.median(np.diff(ctx.scene.frames.loc[s.frames, "clock_s"].to_numpy())))
        return self.stay_per_s ** step
