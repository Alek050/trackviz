"""Who runs toward whom in unravelsports' PressingIntensity (method="teams", ball_method="max").

The paper (Bekkers 2025, arXiv:2501.04712v2, Eq. 1-3) has DEFENDER i run to ATTACKER j's
extrapolated position d_j = r_j + v_j, after reacting d_i = r_i + v_i * tau_r, with the angular
penalty on the defender's velocity u = v_i. This builds one synthetic frame, calls the model's own
per-frame routine, and compares its time-to-intercept matrix with the paper's formula and with the
same formula with the roles swapped. It also prints which team the `orient` labels put in rows.

The frame: H owns the ball and h1 carries it, sprinting away from a1; h2 is a static attacker, a1
a static defender 5 m behind h1, and a2 a defender sprinting at h2. Rows are ordered as fit()
orders them: the ball-owning team, then the other, then the ball.

Run in an environment with Python >= 3.11 and `pip install unravelsports==1.2.1`:
    python docs/research/checks/unravel_pressing_intensity.py
"""
from types import SimpleNamespace

import numpy as np
import polars as pl
from unravel.soccer.dataset.kloppy_polars import Constant
from unravel.soccer.models.pressing_intensity import PressingIntensity
from unravel.soccer.models.utils import probability_to_intercept

TAU_R, V_MAX, SIGMA, T_THR, EPS = 0.7, 12.0, 0.45, 1.5, 1e-10


def tti(r_p: np.ndarray, v_p: np.ndarray, r_t: np.ndarray, v_t: np.ndarray) -> float:
    """Eq. 1-3 of the paper: presser p intercepts target t."""
    d_t = r_t + v_t
    d_p = r_p + v_p * TAU_R
    u, v = v_p, d_t - r_p
    beta = np.arccos(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + EPS))
    return TAU_R + np.linalg.norm(d_t - d_p) / V_MAX + np.linalg.norm(u) * beta / np.pi


FRAME = [
    ("h1", "H", 0.0, 0.0, 7.0, 0.0, True),
    ("h2", "H", 10.0, 10.0, 0.0, 0.0, False),
    ("a1", "A", -5.0, 0.0, 0.0, 0.0, False),
    ("a2", "A", 2.0, 10.0, 7.0, 0.0, False),
    ("ball", Constant.BALL, 0.5, 0.0, 7.0, 0.0, False),
]
obj, team, x, y, vx, vy, carrier = map(list, zip(*FRAME))
n = len(FRAME)
args = [pl.Series(x), pl.Series(y), pl.Series([0.0] * n), pl.Series(vx), pl.Series(vy),
        pl.Series([0.0] * n), pl.Series(np.hypot(vx, vy)), pl.Series(team),
        pl.Series(["H"] * n), pl.Series(obj), pl.Series(carrier)]

# built without __init__, which would demand a KloppyPolarsDataset
pi = object.__new__(PressingIntensity)
pi._method, pi._ball_method, pi._orient, pi._line_method = "teams", "max", "ball_owning", None
pi._speed_threshold, pi._reaction_time, pi._sigma, pi._time_threshold = None, TAU_R, SIGMA, T_THR
pi.settings = SimpleNamespace(max_player_speed=V_MAX, home_team_id="H")
out = pi._PressingIntensity__compute(args)
code = np.array(out["time_to_intercept"])
print("rows    :", out["rows"])
print("columns :", out["columns"])
print("code TTI:\n", code.round(4))

pos = {o: np.array([xx, yy, 0.0]) for o, _, xx, yy, *_ in FRAME}
vel = {o: np.array([a, b, 0.0]) for o, _, _, _, a, b, _ in FRAME}
paper, swapped = np.zeros_like(code), np.zeros_like(code)
for i, row in enumerate(out["rows"]):
    for j, col in enumerate(out["columns"]):
        # ball_method="max" merges the ball into its carrier
        targets = [col, "ball"] if col == "h1" else [col]
        paper[i, j] = min(tti(pos[row], vel[row], pos[t], vel[t]) for t in targets)
        swapped[i, j] = min(tti(pos[t], vel[t], pos[row], vel[row]) for t in targets)
print("paper TTI (defender row runs to attacker column):\n", paper.round(4))
print("swapped TTI (attacker column runs to defender row):\n", swapped.round(4))
print("code == paper   :", np.allclose(code, paper))
print("code == swapped :", np.allclose(code, swapped))
print("PTI code :\n", probability_to_intercept(code, SIGMA, T_THR).round(3))
print("PTI paper:\n", probability_to_intercept(paper, SIGMA, T_THR).round(3))

for orient in ("ball_owning", "pressing"):
    pi._orient = orient
    o = pi._PressingIntensity__compute(args)
    print(f"orient={orient!r}: rows={o['rows']} columns={o['columns']}")
