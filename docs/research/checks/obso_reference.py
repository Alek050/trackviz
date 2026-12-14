"""OBSO against its reference, piece by piece on one frame; exploratory, with no sheet.

The reference is openstarlab-spaceeval 0.0.10's `calc_obso`, of LaurieOnTracking's lineage. Its
control is LaurieOnTracking's own pitch control (Metrica_PitchControl.py at commit 7ed3ff8, MIT),
with its default parameters and its offside check, on its grid of 50 by 32 cells over 106 by 68 m;
its transition, the normal distribution 14 m wide that Transition_gauss.csv holds, normalised to
its peak and cut round the ball's cell; its score, LaurieOnTracking's EPV grid over its maximum. On
the same frame each piece of `trackviz.obso` is computed on the reference's cells:

  control     the reference's, fed to both, so one array;
  transition  `obso.transition` with no weight on control and σ = 14 m, at a peak of 1: on the
              reference's own sample points, where the formula alone is compared, then round the
              ball itself, where the reference's snap of the ball to a cell and its sampling show;
  score       `obso.scoring` reading the reference's EPV grid as an xG; the reference mirrors the
              pitch where `obso` turns it half a turn, which differ for a team attacking towards -x
              by the grid's own asymmetry across the pitch, printed;
  OBSO        the product of the three.

Then the variant the package declares (`trackviz.obso`): databallpy's control (`obso.control`, the
attackers in an offside position left out) against the reference's on its cells, and the package's
OBSO, the paper's σ and α with the package's location xG, once with each control. The formula is
held to float64's rounding, since the CSV writes every value to 17 significant digits.

Run with LaurieOnTracking cloned at 7ed3ff8 and openstarlab-spaceeval 0.0.10's wheel unpacked:
    python docs/research/checks/obso_reference.py LAURIE_DIR OPENSTARLAB_DIR
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from trackviz import obso, xg
from trackviz.pitch_control import velocities
from trackviz.scene import Scene

# The approved figures' frame, a carrier near the box with five options; the reference's control
# grid (its defaults); Transition_gauss.csv's spread, its second moment on its samples; and float64
# at 17 significant digits, at a peak of 1
MATCH, FRAME = 1996435, 49465
FIELD, CELLS_X = (106.0, 68.0), 50
SIGMA_REF = 14.0
TOL = 1e-12
SIDE = {"home": "Home", "away": "Away"}


def laurie_control(mpc, ctx, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """LaurieOnTracking's PPCF for `side` on its own grid, from the frame written as its tracking
    tables, with the package's causal velocities; and the seconds it took."""
    p = ctx.players
    vx, vy = velocities(p, causal=True)
    rows = {}
    for team in ("home", "away"):
        on = (p["team"] == team).to_numpy()
        rows[team] = pd.DataFrame([{f"{SIDE[team]}_{pid}_{k}": v
                                    for pid, *values in zip(p["player_id"][on], p["x"][on],
                                                            p["y"][on], vx[on], vy[on])
                                    for k, v in zip(("x", "y", "vx", "vy"), values)}])
    roster = ctx.match.roster
    keepers = roster.loc[roster["position"].eq("GK") & roster["player_id"].isin(p["player_id"])]
    gk = tuple(str(int(keepers.loc[keepers["team"] == t, "player_id"].iat[0]))
               for t in ("home", "away"))
    ball = (float(ctx.frame["ball_x"]), float(ctx.frame["ball_y"]))
    events = pd.DataFrame({"Start Frame": [0], "Team": [SIDE[side]], "Start X": [ball[0]],
                           "Start Y": [ball[1]]})
    t0 = time.perf_counter()
    ppcf, xgrid, ygrid = mpc.generate_pitch_control_for_event(
        0, events, rows["home"], rows["away"], mpc.default_model_params(), gk, field_dimen=FIELD,
        n_grid_cells_x=CELLS_X, offsides=True)
    return ppcf, xgrid, ygrid, time.perf_counter() - t0


def reference(ref: Path, ball: tuple[float, float], sign: float) -> tuple[np.ndarray, np.ndarray,
                                                                           int, int]:
    """calc_obso's transition and score at the frame, each at a peak of 1, and the ball's cell."""
    trans = np.loadtxt(ref / "Transition_gauss.csv", delimiter=",")
    trans = trans / trans.max()
    bx = min(max(int((ball[0] + 52.5) // (105 / 50)), 0), 49)
    by = min(max(int((ball[1] + 34) // (68 / 32)), 0), 31)
    epv = np.loadtxt(ref / "EPV_grid.csv", delimiter=",")
    epv = epv / epv.max()
    return trans[31 - by:63 - by, 49 - bx:99 - bx], epv if sign > 0 else np.fliplr(epv), bx, by


def epv_xg(ref: Path):
    """The reference's EPV grid over its maximum as an xG of a spot in the attack's frame, read
    as get_EPV_at_location reads it for a team attacking left to right."""
    epv = np.loadtxt(ref / "EPV_grid.csv", delimiter=",")
    epv = epv / epv.max()
    ny, nx = epv.shape
    dx, dy = FIELD[0] / nx, FIELD[1] / ny

    def f(x: np.ndarray, y: np.ndarray, goal: float) -> np.ndarray:
        ix = np.clip(((x + FIELD[0] / 2 - 1e-4) / dx).astype(int), 0, nx - 1)
        iy = np.clip(((y + FIELD[1] / 2 - 1e-4) / dy).astype(int), 0, ny - 1)
        return epv[iy, ix]

    return f, epv


def peak(a: np.ndarray) -> np.ndarray:
    return a / a.max()


def main() -> None:
    parser = argparse.ArgumentParser(description="OBSO against its reference, piece by piece.")
    parser.add_argument("laurie", type=Path, help="LaurieOnTracking's clone")
    parser.add_argument("openstarlab", type=Path, help="openstarlab-spaceeval 0.0.10, unpacked")
    parser.add_argument("--match", type=int, default=MATCH)
    parser.add_argument("--frame", type=int, default=FRAME)
    args = parser.parse_args()
    sys.path.insert(0, str(args.laurie))
    import Metrica_PitchControl as mpc  # noqa: E402  (LaurieOnTracking's, from argv)
    ref = args.openstarlab / "spaceeval" / "sports" / "soccer" / "obso" / "c_obso_repo"

    ctx = Scene.load(args.match).at(args.frame)
    side = obso.attacking(ctx)
    sign = obso.direction(ctx, side)
    goal = ctx.match.pitch_length / 2
    ball = (float(ctx.frame["ball_x"]), float(ctx.frame["ball_y"]))
    ppcf, xgrid, ygrid, laurie_s = laurie_control(mpc, ctx, side)
    t_ref, s_ref, bx, by = reference(ref, ball, sign)
    obso_ref = ppcf * t_ref * s_ref
    print(f"Exploratory, no sheet. Match {args.match}, frame {args.frame}: {side} attacks "
          f"towards {'+' if sign > 0 else '-'}x, ball at ({ball[0]:.2f}, {ball[1]:.2f}), in the "
          f"reference's cell ({bx}, {by}); its control took {laurie_s:.1f} s on "
          f"{ppcf.size} cells\n")

    ones = np.ones_like(ppcf)
    xs = np.linspace(-105, 105, 100)[49 - bx:99 - bx]
    ys = np.linspace(-68, 68, 64)[31 - by:63 - by]
    t_formula = peak(obso.transition(xs, ys, (0.0, 0.0), ones, SIGMA_REF, 0.0))
    t_ball = peak(obso.transition(xgrid, ygrid, ball, ones, SIGMA_REF, 0.0))
    value, epv = epv_xg(ref)
    s_ours = obso.scoring(xgrid, ygrid, value, goal, sign)
    obso_ours = ppcf * t_ball * s_ours
    lines = [("control, the reference's fed to both", 0.0),
             ("transition on the reference's sample points", np.abs(t_formula - t_ref).max()),
             ("transition round the ball itself", np.abs(t_ball - t_ref).max()),
             ("score, its EPV read as an xG", np.abs(s_ours - s_ref).max()),
             ("OBSO, the product, at the reference's peak", np.abs(peak(obso_ours)
                                                                 - peak(obso_ref)).max())]
    print("| piece | largest difference |\n|---|---:|")
    for name, d in lines:
        print(f"| {name} | {d:.3g} |")
    held = lines[1][1] <= TOL and (sign < 0 or lines[3][1] <= TOL)
    print(f"\nthe formula within float64's rounding ({TOL:g}): {'yes' if held else 'NO'}; the "
          f"EPV grid's own asymmetry across the pitch, which parts a mirror from a half turn: "
          f"{np.abs(epv - np.flipud(epv)).max():.3g}")
    print(f"OBSO summed: the reference {obso_ref.sum():.4f}, ours on its pieces "
          f"{obso_ours.sum():.4f} (at a peak transition of 1, not a probability)\n")

    t0 = time.perf_counter()
    x1, y1, c1 = obso.control(ctx, side)
    ours_s = time.perf_counter() - t0
    gx, gy = np.meshgrid(xgrid, ygrid)
    c_db = RegularGridInterpolator((y1, x1), c1)(np.c_[gy.ravel(), gx.ravel()]).reshape(gx.shape)
    diff = np.abs(c_db - ppcf)
    print(f"Variant: databallpy's control against the reference's, on its cells, "
          f"{ours_s:.2f} s on {c1.size} cells: mean |difference| {diff.mean():.3f}, largest "
          f"{diff.max():.3f}, Pearson {np.corrcoef(c_db.ravel(), ppcf.ravel())[0, 1]:.3f}; "
          f"databallpy's from {c1.min():.3f} to {c1.max():.3f}, the reference's from "
          f"{ppcf.min():.3f} to {ppcf.max():.3f}")
    b = xg.fit()
    s_pkg = obso.scoring(xgrid, ygrid, lambda x, y, g: xg.value(x, y, g, b), goal, sign)
    rows = {}
    for name, c in (("the reference's control", ppcf), ("databallpy's control", c_db)):
        o = s_pkg * c * obso.transition(xgrid, ygrid, ball, c)
        rows[name] = o
        at = np.unravel_index(o.argmax(), o.shape)
        print(f"the package's OBSO (σ {obso.SIGMA_M} m, α {obso.ALPHA}, its location xG) with "
              f"{name}: {100 * o.sum():.2f}% to score with the next on-ball event, highest at "
              f"({xgrid[at[1]]:.1f}, {ygrid[at[0]]:.1f})")
    a, b2 = rows.values()
    print(f"the two fields' Pearson {np.corrcoef(a.ravel(), b2.ravel())[0, 1]:.3f}; on the "
          f"package's own grid of {c1.size} cells, "
          f"{100 * obso.opportunity(ctx, lambda x, y, g: xg.value(x, y, g, b)).obso.sum():.2f}%")


if __name__ == "__main__":
    main()
