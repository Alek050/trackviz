"""A stride for the bodies with no pose, measured on covered bodies as render3d_strides.prereg.md
fixes it.

Stretches of measured runs are covered as if the pose had not resolved them, with the measured
frame before them kept, so a stride starts in phase as most real stretches do, and nothing after
them. Each is dressed by `trackviz.strides.dress` from a library without its own player's bodies
within BAR pose frames, in twelve configurations and four controls, and scored by how far its 23
fitted keypoints lie from the covered body's own.

    python docs/research/checks/render3d_strides.py --look ARRAYS.npz   # seen before fixing
    python docs/research/checks/render3d_strides.py --known          # a case with a known answer
    python docs/research/checks/render3d_strides.py --run OUT.parquet
    python docs/research/checks/render3d_strides.py --report OUT.parquet
"""
import argparse
import hashlib
import itertools
import pathlib
import time

import numpy as np
import pandas as pd

from trackviz import avatar, cache, pose, strides
from trackviz.orientation import angular_error, facing_from_axis

SHEET = pathlib.Path(__file__).with_name("render3d_strides.prereg.md")
STRETCH, BAR, PER_BAND, SEED = 77, 250, 50, 20261130
BANDS = ((0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, np.inf))
CONFIGS = [(frame, own, period) for frame in strides.FRAMES for own in (False, True)
           for period in (5, 12, 25)]
CONTROLS = ("stance", "random", "speed", "itself")
PLAIN = "travel/any/12"
# the second window the 3D checks read (check_realism.py --window): its pose frames are in no
# stretch
SECOND = (1925299, 44214, 44290)
KEYPOINTS = [pose.JOINTS.index(j) for j in avatar.COCO.values()]


def name(frame: str, own: bool, period: int) -> str:
    return f"{frame}/{'own' if own else 'any'}/{period}"


def picked(lib: strides.Library) -> pd.DataFrame:
    """The covered stretches: for each match, PER_BAND starts in each band of mean speed, among
    the rows with a row of their run before them and STRETCH rows of it from them on, drawn with
    SEED. A row per stretch: its first library row, match, player, pose frame, band."""
    speed = np.linalg.norm(strides.way(lib.moves), axis=-1)
    total = np.r_[0, np.cumsum(speed)]
    ends = np.flatnonzero(lib.following < 0)
    to_end = np.repeat(ends, np.diff(np.r_[-1, ends])) - np.arange(len(lib))
    first = np.r_[True, lib.following[:-1] < 0]
    starts = np.flatnonzero((to_end >= STRETCH - 1) & ~first)
    lo, hi = (float(pose.pose_frame(f)) for f in SECOND[1:])
    second = ((lib.match[starts] == SECOND[0]) & (lib.frame[starts] + STRETCH > lo)
              & (lib.frame[starts] <= hi))
    starts = starts[~second]
    mean = (total[starts + STRETCH] - total[starts]) / STRETCH
    rng, rows = np.random.default_rng(SEED), []
    for match in np.unique(lib.match):
        for band, (a, b) in enumerate(BANDS):
            pool = starts[(lib.match[starts] == match) & (mean >= a) & (mean < b)]
            take = rng.choice(pool, min(PER_BAND, len(pool)), replace=False)
            rows += [(int(s), int(match), int(lib.player[s]), int(lib.frame[s]), band)
                     for s in np.sort(take)]
    return pd.DataFrame(rows, columns=["row", "match", "player", "frame", "band"])


def window(lib: strides.Library, start: int) -> dict:
    """A covered stretch as `strides.dress` takes a window, from the body's own tracked point:
    its measured frame before, then STRETCH frames with no body."""
    rows = np.arange(start - 1, start + STRETCH)
    seen = np.zeros((len(rows), 1), bool)
    seen[0] = True
    joints = np.full((len(rows), 1, len(pose.JOINTS), 3), np.nan)
    joints[0, 0] = lib.joints[start - 1]
    return {"tracked": np.zeros((len(rows), 1, 2)), "ball": lib.ball[rows].astype(float),
            "seen": seen, "joints": joints, "moves": lib.moves[rows, None].astype(float)}


def standing(lib: strides.Library) -> np.ndarray:
    """(29, 3) the stance in joints: the library's bodies slower than `avatar.STILL_MPS`, each
    turned to face +x, joint by joint at the mean."""
    still = np.flatnonzero(np.linalg.norm(strides.way(lib.moves), axis=-1) < avatar.STILL_MPS)
    still = still[np.linspace(0, len(still) - 1, min(len(still), 200_000)).astype(int)]
    body = lib.joints[still].astype(float)
    flat = strides._turned(body[..., :2], -lib.facing[still, None])
    return np.nanmean(np.concatenate([flat, body[..., 2:]], -1), 0)


def control(lib: strides.Library, kind: str, start: int, bar: tuple, stance: np.ndarray,
            rng: np.random.Generator, order: np.ndarray, ranked: np.ndarray) -> np.ndarray:
    """(STRETCH, 29, 3) a control's joints for the stretch from `start`: the stance facing the
    ball; a library body taken at random and followed; the body of the nearest speed, looked up
    every 12 pose frames; or the stretch itself, the answer, which reads 0. `order` is the
    library's rows from the slowest to the fastest, and `ranked` their speeds."""
    rows = np.arange(start, start + STRETCH)
    if kind == "itself":
        return lib.joints[rows].astype(float)
    if kind == "stance":
        to_ball = np.arctan2(lib.ball[rows, 1], lib.ball[rows, 0])
        return np.concatenate([strides._turned(stance[None, :, :2], to_ball[:, None]),
                               np.broadcast_to(stance[None, :, 2:], (STRETCH, len(stance), 1))], -1)

    def free(r: int) -> bool:
        return not (lib.match[r] == bar[0] and lib.player[r] == bar[1]
                    and bar[2] <= lib.frame[r] <= bar[3])

    out, row = np.empty((STRETCH, len(pose.JOINTS), 3)), -1
    for i, target in enumerate(rows):
        row = lib.following[row] if row >= 0 else -1
        if kind == "speed" and i % 12 == 0:
            mine = float(np.linalg.norm(strides.way(lib.moves[target])))
            at = int(np.clip(np.searchsorted(ranked, mine), 0, len(order) - 1))
            row = next(int(order[k]) for k in itertools.chain.from_iterable(
                (at + s, at - s) for s in range(len(order))) if 0 <= k < len(order)
                and free(int(order[k])))
        while row < 0 or not free(row):
            row = int(rng.integers(len(lib)))
        by = lib.turn(row, lib.moves[target], lib.ball[target], "travel")
        body = lib.joints[row].astype(float)
        out[i] = np.concatenate([strides._turned(body[:, :2], by), body[:, 2:]], 1)
    return out


def scores(lib: strides.Library, own: np.ndarray, dressed: np.ndarray, donor: np.ndarray | None
           ) -> dict:
    """How a dressed stretch reads against the covered body's own joints `own`, both (STRETCH, 29,
    3) from the tracked point: d, the mean distance of the 23 keypoints in centimetres; how far
    the two bodies face apart, in degrees; and how often the donor changes."""
    gap = np.linalg.norm(dressed[:, KEYPOINTS] - own[:, KEYPOINTS], axis=-1)
    ls, rs = pose.JOINTS.index("lShoulder"), pose.JOINTS.index("rShoulder")
    way = [facing_from_axis(*b[:, ls, :2].T, *b[:, rs, :2].T) for b in (dressed, own)]
    turned = np.degrees(angular_error(*way))
    changes = 0 if donor is None else int((donor[1:] != lib.following[donor[:-1]]).sum())
    return {"d": float(np.nanmean(gap) * 100), "changes": changes,
            "facing": float(np.nanmean(turned)) if np.isfinite(turned).any() else np.nan}


def look(arrays: str) -> None:
    """What the sheet saw before it was fixed, with no body dressed: on a window's kept arrays
    (`prototypes/viewer3d/check_realism.py --save`, of a build whose bodies with no pose stand),
    who has no pose, for how long and how fast he moves, and what the boots of a moving body do
    against its tracked point; and on the two pose matches, how many measured bodies sit in a run
    by speed, the second window's own pose frames left out."""
    d = np.load(arrays, allow_pickle=True)
    measured, speed = d["measured"], np.linalg.norm(d["velocity"], axis=-1)
    lost, (p, n) = ~measured, measured.shape
    gaps = [(a, b) for k in range(n) for a, b in zip(*(np.flatnonzero(np.diff(
        np.r_[0, lost[:, k].astype(int), 0]))[i::2] for i in (0, 1)))]
    length = np.array([b - a for a, b in gaps])
    inside = sum(a > 0 and b < p for a, b in gaps)
    print(f"{pathlib.Path(arrays).name}: {lost.sum()} of {lost.size} body-frames with no pose "
          f"({lost.mean():.1%}), in {len(gaps)} stretches of {lost.any(0).sum()} players, "
          f"{np.median(length):.0f} pose frames at the median and {length.min()} to "
          f"{length.max()}; {inside} between two measured frames, {len(gaps) - inside} to an end")
    print("  with no pose and measured, by speed (under 2, 2 to 4, 4 to 6, 6 m/s or more): "
          + "; ".join(f"{(lost & (speed >= a) & (speed < b)).sum()} and "
                      f"{(measured & (speed >= a) & (speed < b)).sum()}" for a, b in BANDS))
    side, fps = int(d["left"]), pose.POSE_FPS
    feet = np.stack([d["boots"][:, :, :side, :2].mean(2), d["boots"][:, :, side:, :2].mean(2)], 2)
    against = np.linalg.norm(np.gradient(feet - d["tracked"][:, :, None], axis=0), axis=-1) * fps
    part, second = against.max(-1) / np.maximum(speed, 1e-9), round(fps)
    for label, rows in (("measured", measured), ("with no pose", lost)):
        moving = rows & (speed >= 2.0)
        best = np.array([part[i:i + second, k].max() for k in range(n)
                         for i in range(p - second + 1) if moving[i:i + second, k].all()])
        print(f"  {label}, {moving.sum()} body-frames at 2 m/s or more: the faster boot against "
              f"the tracked point, as a share of the body's speed, median "
              f"{np.median(part[moving]):.2f}, under a quarter on "
              f"{(part[moving] < 0.25).mean():.1%}; over {len(best)} whole seconds, at least "
              f"{best.min():.2f}, median {np.median(best):.2f}, at most {best.max():.2f}")
    lo, hi = (float(pose.pose_frame(f)) for f in SECOND[1:])
    for match in pose.matches():
        j = pd.read_parquet(cache.path("pose_joints", match),
                            columns=["pose_frame_id", "player_id", "nose_x"])
        j = j[j.nose_x.notna()].drop(columns="nose_x")
        if match == SECOND[0]:
            j = j[(j.pose_frame_id < np.ceil(lo)) | (j.pose_frame_id > np.floor(hi))]
        t = cache.load(match, "players", columns=["frame_id", "player_id", "vx", "vy"])
        t = t.sort_values(["player_id", "frame_id"], ignore_index=True)
        heading = np.arctan2(t.vy, t.vx)
        turn = np.abs(np.arctan2(np.sin(heading.diff()), np.cos(heading.diff()))) * 10
        t["speed"] = np.hypot(t.vx, t.vy)
        step = t.groupby("player_id").frame_id.diff().eq(1)
        t["turn"] = np.degrees(turn.where(step & (t.speed > 1)))
        j["frame_id"] = np.rint(pose.tracking_frame(j.pose_frame_id)).astype(int)
        j = j.merge(t[["frame_id", "player_id", "speed", "turn"]], on=["frame_id", "player_id"])
        j = j.sort_values(["player_id", "pose_frame_id"], ignore_index=True)
        new = (j.player_id != j.player_id.shift()) | (j.pose_frame_id.diff() != 1)
        j["length"] = j.groupby(new.cumsum()).pose_frame_id.transform("size")
        long = j[j.length >= strides.RUN_FRAMES]
        print(f"{match}: {len(j)} measured bodies on the pitch, {len(long) / len(j):.1%} of them "
              f"in runs of {strides.RUN_FRAMES} pose frames or more; seconds of those by speed "
              f"(m/s) and turn (deg/s) of the tracking; players with one at 6 m/s or more: "
              f"{long[long.speed >= 6].player_id.nunique()} of {j.player_id.nunique()}")
        table = pd.crosstab(pd.cut(long.speed, [0, 2, 4, 6, 8, np.inf], right=False),
                            pd.cut(long.turn.fillna(0), [0, 30, 90, np.inf], right=False))
        print((table / fps).round(0).astype(int).to_string())


def known(lib: strides.Library) -> None:
    """A run covered and dressed from a library that still holds it gives itself back: in the
    ball's frame on every stretch, and in the travel frame on the ones that never slow under
    WALK_MPS and half a metre per second more, since a slower body is turned to face the ball,
    which the body it was need not do."""
    stretches, ok = picked(lib).groupby(["match", "band"]).head(5), True
    speed = np.linalg.norm(strides.way(lib.moves), axis=-1)
    for frame in strides.FRAMES:
        rows = [int(s) for s in stretches.row if frame == "ball"
                or speed[s - 1:s + STRETCH].min() >= strides.WALK_MPS + 0.5]
        worst, taken = 0.0, 0
        for s in rows:
            out = strides.dress(lib, **window(lib, s), frame=frame)
            taken += int((out.donor[1:, 0] == np.arange(s, s + STRETCH)).all())
            worst = max(worst, float(np.nanmax(np.abs(out.joints[1:, 0]
                                                      - lib.joints[s:s + STRETCH]))))
        good = bool(rows) and taken == len(rows) and worst < 1e-5
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  in the {frame} frame a covered stretch dressed from "
              f"a library that still holds it takes its own rows on {taken} of {len(rows)} "
              f"stretches, its joints at most {worst:.1e} m from its own")
    if not ok:
        raise SystemExit(1)


def run(lib: strides.Library, out: str) -> None:
    """Every configuration and control on every picked stretch, a row each in `out`."""
    stretches, stance, rng = picked(lib), standing(lib), np.random.default_rng(SEED)
    print(stretches.groupby(["match", "band"]).size().unstack().to_string())
    order = np.argsort(np.linalg.norm(strides.way(lib.moves), axis=-1))
    ranked = np.linalg.norm(strides.way(lib.moves[order]), axis=-1)
    rows, near, t0 = [], np.inf, time.perf_counter()
    for s in stretches.itertuples():
        own = lib.joints[s.row:s.row + STRETCH].astype(float)
        bar = (s.match, s.player, s.frame - BAR, s.frame + STRETCH - 1 + BAR)
        base = {"row": s.row, "match": s.match, "player": s.player, "band": s.band}
        for frame, mine, period in CONFIGS:
            got = strides.dress(lib, **window(lib, s.row), frame=frame, period=period,
                                own=[(s.match, s.player)] if mine else None, barred=[bar])
            donor = got.donor[1:, 0]
            same = (lib.match[donor] == s.match) & (lib.player[donor] == s.player)
            if same.any():
                # how far a donor of the stretch's own player lies from the stretch, either side
                at = lib.frame[donor][same]
                near = min(near, float(np.maximum(s.frame - at, at - (s.frame + STRETCH - 1))
                                       .min()))
            rows.append({**base, "config": name(frame, mine, period),
                         **scores(lib, own, got.joints[1:, 0], donor)})
        for kind in CONTROLS:
            body = control(lib, kind, s.row, bar, stance, rng, order, ranked)
            rows.append({**base, "config": kind, **scores(lib, own, body, None)})
    table = pd.DataFrame(rows)
    table["nearest_own_donor"] = near
    table.to_parquet(out)
    print(f"{len(stretches)} stretches, {len(CONFIGS)} configurations and {len(CONTROLS)} "
          f"controls in {time.perf_counter() - t0:.0f} s, kept in {out}")
    if not leak(near):
        raise SystemExit(1)


def leak(near: float) -> bool:
    """The no-leak line: how far the nearest donor of a stretch's own player lies from it."""
    ok = near > BAR
    print(f"{'PASS' if ok else 'FAIL'}  the nearest donor of a stretch's own player lies "
          f"{near:.0f} pose frames from the stretch (over {BAR} asked)")
    return ok


def interval(table: pd.DataFrame, a: str, b: str, draws: int = 1000) -> tuple[float, float, float]:
    """The mean of d under `a` less under `b` over the stretches, and its 95% interval from
    `draws` resamples of players, a player in a match being the unit."""
    wide = table[table.config.isin([a, b])].pivot_table(index=["match", "player", "row"],
                                                        columns="config", values="d")
    diff = (wide[a] - wide[b]).rename("diff").reset_index()
    units = [g["diff"].to_numpy() for _, g in diff.groupby(["match", "player"])]
    rng = np.random.default_rng(SEED)
    means = [np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))]).mean()
             for _ in range(draws)]
    return float(diff["diff"].mean()), *np.percentile(means, [2.5, 97.5])


def report(out: str) -> None:
    """The choice per fold, the pooled score against the controls and what ships."""
    table = pd.read_parquet(out)
    print(f"sheet {hashlib.sha256(SHEET.read_bytes()).hexdigest()}")
    clean = leak(float(table.nearest_own_donor.iloc[0]))
    configs = [name(*c) for c in CONFIGS]
    mean = table.groupby(["match", "config"]).d.mean().unstack()
    matches, folds = list(mean.index), []
    for chose, scored in itertools.permutations(matches):
        best = mean.loc[chose, configs].idxmin()
        if chose == scored:
            raise SystemExit("a fold chose and scored on one match")
        print(f"chosen on {chose}: {best} ({mean.loc[chose, best]:.2f} cm there); scored on "
              f"{scored}: {mean.loc[scored, best]:.2f} cm, the stance "
              f"{mean.loc[scored, 'stance']:.2f}, a random body {mean.loc[scored, 'random']:.2f}, "
              f"the speed alone {mean.loc[scored, 'speed']:.2f}, itself "
              f"{mean.loc[scored, 'itself']:.2f}")
        fold = table[(table.match == scored) & table.config.isin([best, *CONTROLS])].copy()
        fold["config"] = fold.config.replace({best: "chosen"})
        folds.append(fold)
    pooled = pd.concat(folds)
    for against in ("stance", "random", "speed"):
        d, lo, hi = interval(pooled, "chosen", against)
        print(f"pooled over the two folds, the chosen configuration less {against}: {d:+.2f} cm "
              f"[{lo:+.2f}, {hi:+.2f}], {pooled.groupby(['match', 'player']).ngroups} players")
    overall = table[table.config.isin(configs)].groupby("config").d.mean().sort_values()
    ships = overall.index[0]
    d, lo, hi = interval(table, ships, PLAIN) if ships != PLAIN else (0.0, 0.0, 0.0)
    print(f"lowest over both matches: {ships} at {overall.iloc[0]:.2f} cm; less {PLAIN}: {d:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}]; ships {PLAIN if lo <= 0 <= hi else ships}")
    print("every configuration and control, cm (mean d), degrees apart in facing, donor changes "
          "a stretch:")
    print(table.groupby("config")[["d", "facing", "changes"]].mean().round(2)
          .loc[[*configs, *CONTROLS]].to_string())
    print("d by band of mean speed (under 2, 2 to 4, 4 to 6, 6 m/s or more), cm:")
    print(table.groupby(["config", "band"]).d.mean().unstack().round(2)
          .loc[[*configs, *CONTROLS]].to_string())
    if not clean:
        raise SystemExit("a stretch was dressed from its own neighbourhood: this pass decides "
                         "nothing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--known", action="store_true", help="the case with a known answer")
    parser.add_argument("--run", metavar="OUT", help="score every configuration into this file")
    parser.add_argument("--report", metavar="OUT", help="read a run's file")
    parser.add_argument("--look", metavar="ARRAYS", help="what the sheet saw before it was fixed")
    args = parser.parse_args()
    if args.look:
        look(args.look)
        return
    if args.report:
        report(args.report)
        return
    t0 = time.perf_counter()
    lib = strides.Library.load()
    print(f"{len(lib)} measured bodies of {len(np.unique(lib.match))} matches in "
          f"{int((lib.following < 0).sum())} runs, loaded in {time.perf_counter() - t0:.1f} s")
    if args.known:
        known(lib)
    if args.run:
        run(lib, args.run)


if __name__ == "__main__":
    main()
