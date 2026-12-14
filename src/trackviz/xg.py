"""The expected-goals value of a spot on the pitch: the chance that a shot with the foot from there
scores, from where it is taken alone. It is the value field V(x) by which dangerous accessible
space weighs the space a team can reach (Bischofberger & Baca 2026, Eq. 10).

Its form is accessible-space's own: a logistic regression on the distance to the goal mouth and on
the angle the mouth opens between the posts' centres (interface.py:796-808), the two measured as
the library measures them (utility.py:78-114), except that the goal stands on each match's own
line, where the library's angle fixes it at 52.5 m on every pitch. It is fitted here by maximum
likelihood on every open-play shot taken with the foot in the matches present: a shot whose
possession, or whose assist (the same team's pass just before, in the period), started from a
corner or a free kick is a set piece, and V(x) values the reception of a ground pass or a carry,
which ends in a shot with the foot. The label is a goal of the shooter's team right after the
shot, `game_interruption_after == "goal_for"` on the shot's own row. docs/research/checks/das_xg.py
measures which xG fills V(x), and its preregistered measure keeps this one
(das_xg.deviation-2026-11-12.md).

The fit is cached beside the match caches and redone when the event files or the match sheets it
read have changed (`trackviz.cache.fresh`).

    b = fit()                                       # (intercept, distance, angle)
    v = value(x, y, goal_x=52.5, coef=b)            # x towards the goal at goal_x
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cache
from .config import cache_dir
from .io import skillcorner as sc
from .io.skillcorner import Root

EVENTS = ["event_type", "period", "team_id", "end_type", "frame_start", "frame_end",
          "game_interruption_before", "game_interruption_after", "x_end", "y_end", "is_header"]
SET_PIECES = ("corner_for", "free_kick_for")
# the posts' centres from the middle of the mouth, as the library places them (utility.py:83-85):
# half the 7.32 m mouth plus a 6 cm post
POST_Y = 7.32 / 2 + 0.06
VERSION = 1


def shots(match_id: int | str, root: Root = None) -> pd.DataFrame:
    """Every shot of one match: why it is left out of the fit ("" when it is in), the goal's line
    of its pitch, its spot in the shooter's attack (+x towards the goal), and its label."""
    ev = sc.read_events(match_id, columns=EVENTS, root=root)
    pp = ev[ev["event_type"] == "player_possession"].sort_values(["frame_start", "frame_end"],
                                                                 kind="stable")
    prev = pp.shift(1)
    assist = ((prev["period"] == pp["period"]) & (prev["team_id"] == pp["team_id"])
              & (prev["end_type"] == "pass")).fillna(False).astype(bool)
    shot = (pp["end_type"] == "shot").to_numpy()
    s, before = pp[shot], prev["game_interruption_before"].where(assist)[shot]
    left_out = np.select(
        [s["game_interruption_before"].isin(SET_PIECES).to_numpy(),
         before.isin(SET_PIECES).to_numpy(), s["is_header"].fillna(False).astype(bool).to_numpy(),
         s[["x_end", "y_end"]].isna().any(axis=1).to_numpy()],
        ["from a set piece", "assisted from a set piece", "a header", "no location"], default="")
    return pd.DataFrame({"match_id": int(match_id), "frame_id": s["frame_end"].to_numpy(),
                         "x": s["x_end"].to_numpy(float), "y": s["y_end"].to_numpy(float),
                         "goal_x": sc.read_match(match_id, root).pitch_length / 2,
                         "goal": (s["game_interruption_after"] == "goal_for").to_numpy(),
                         "left_out": left_out})


def features(x: np.ndarray, y: np.ndarray, goal_x: float | np.ndarray) -> np.ndarray:
    """(n, 2) the distance from each spot to the nearest point of the goal mouth and the angle the
    mouth opens there between the posts' centres, in metres and radians, with the goal line at
    `goal_x` and the spots in the attack's frame."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dist = np.hypot(x - goal_x, y - np.clip(y, -POST_Y, POST_Y))
    ax_, ay = goal_x - x, POST_Y - y
    bx, by = goal_x - x, -POST_Y - y
    norm = np.hypot(ax_, ay) * np.hypot(bx, by)
    # on a post's centre the library divides by infinity instead, which reads as a right angle
    cos = np.where(norm > 0, (ax_ * bx + ay * by) / np.where(norm > 0, norm, 1.0), 0.0)
    return np.c_[dist, np.abs(np.arccos(np.clip(cos, -1.0, 1.0)))]


def logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
    """(intercept, coefficients) of a logistic regression by maximum likelihood, the coefficients
    under an L2 penalty of l2 / 2 * |w|² when l2 > 0 (scikit-learn's C = 1 / l2) and the intercept
    never penalised, by Newton-Raphson: the objective is convex, so any solver's optimum is this."""
    A = np.c_[np.ones(len(X)), X]
    pen = l2 * np.diag(np.r_[0.0, np.ones(A.shape[1] - 1)])
    b = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(A @ b)))
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + pen, A.T @ (y - p) - pen @ b)
        b += step
        if np.abs(step).max() < 1e-10:
            return b
    raise RuntimeError("the logistic fit did not converge in 100 Newton steps")


def value(x: np.ndarray, y: np.ndarray, goal_x: float, coef: np.ndarray) -> np.ndarray:
    """V at spots in the attack's frame, the goal line at `goal_x`, any shape of array."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    f = features(x.ravel(), y.ravel(), goal_x)
    return (1.0 / (1.0 + np.exp(-(coef[0] + f @ coef[1:])))).reshape(x.shape)


def _sources(root: Root) -> dict:
    return {f"{m}_{s}": sc.match_file(m, s, root) for m in sc.match_ids(root)
            for s in ("dynamic_events.csv", "match.json")}


def fit(root: Root = None) -> np.ndarray:
    """(intercept, distance, angle) fitted on the open-play shots with the foot of every match
    present, cached and refitted when the files it read change."""
    target = cache_dir(root) / f"xg_location_v{VERSION}.parquet"
    files = _sources(root)
    if cache.fresh(target, files):
        return pd.read_parquet(target)["coef"].to_numpy()
    df = pd.concat([shots(m, root) for m in sc.match_ids(root)], ignore_index=True)
    df = df[df["left_out"] == ""]
    coef = logistic(features(df["x"], df["y"], df["goal_x"].to_numpy()),
                    df["goal"].to_numpy(float))
    cache.write(pd.DataFrame({"coef": coef}), target, cache.stamp(files))
    return coef
