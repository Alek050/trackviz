"""The 3D page of a window or of a whole match, window by window, each built as
`trackviz.viewer.data` builds one.

Every unbroken run of frames that carry the same 22 in one period is cut into windows of at most
WINDOW_F frames. The runs leave out the frames the tracking has no player on, which the page's
clock skips, and on the frames they keep the tracking has the ball (tests/test_viewer.py). Each
window is built with OVERLAP_F more on either side, inside its run, which is built and dropped,
so that a window's inside comes close to what a longer build draws there; `check` measures how
close, on a card that holds the longer build. A window travels as one gzipped binary
(`trackviz.viewer.pack`); an index of the match (its players and kits, the avatar, the timeline
and the windows) is inlined into a copy of the package's page.html, which fetches each window as
the clock nears it. After a goal the ball rests in the goal, on the turf where the shot reached
the goal mouth, until the kick-off (`rests`). Every window's pose correctives go on one basis,
the first window's, kept in the windows' folder as basis.npy so that
processes building parts of the match share it; they refuse to start before a run of the whole
match has written it. Every file goes through a temporary of its own, as trackviz.cache writes. A
page of one window (`build` with `window`) holds it inline, in one file; a whole match's page,
match.html say, has its windows beside it, match/w_NNN.bin, with match/tail_NNN.npz for the next
window's join and match/bodies_NNN.parquet, the window's bodies' extents on the tracking, which
the build gathers into the cache the 2D offside layer reads (`trackviz.scene.Scene.bodies`). Both
carry the provider's data.
"""
import base64
import io
import json
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .. import (avatar, cache, kit, kitcolours, offside, phases, pose, presets, rotations,
               strides, style, timeline)
from ..events import unmirror
from ..io import skillcorner as sc
from . import PALETTE, Window, moved, pack, ports
from . import data as bd
from . import layers as on_turf

WINDOW_F, OVERLAP_F = 600, 40         # 60 s windows, 4 s either side built and dropped
REST_BEHIND_M, REST_EASE_S = 1.0, 0.6  # a scored ball's rest behind the goal line, and its way in
REST_Y_M = 7.32 / 2 - bd.BALL_RADIUS_M  # Law 1's 7.32 m between the posts, the whole ball inside
# Two windows of one run are built apart, and an estimated body's posture or a planted foot can come
# out differently either side of their join: the later one starts on the earlier one's own build
# of those frames and eases into its own over JOIN_P pose frames (1 s), each body set down on the
# turf again as it is drawn (`join`).
JOIN_P = 25
# A row of the index's events (`event_list`): its id, seconds on the page's clock and how long it
# lasts, its type and kind, who and with whom, the match clock's second and the half, the furthest
# line it breaks, whether the pass arrived and whether a goal came within 10 s
EVENT_COLUMNS = ("id", "t", "dur", "type", "kind", "player", "other", "clock", "period", "line",
                 "arrived", "goal")
# The page offers to move any set of up to SETS of the eleven without the ball: 231 searches, where
# every set of them would be 2,047
SETS = 3
PAGE = Path(__file__).with_name("page.html")


@dataclass
class MatchContext:
    """What every window of one match reads: its sheet, events and phases, the cached tracking,
    the whole match's pose joints, the avatar, where each goal's ball rests, the measured bodies
    that lend a stride to the ones with no pose, the layers drawn by output type with the
    match's kits and the process they run in beside the fit (`trackviz.viewer.layers.start`),
    and an annealing's search to play on its frame, with those that move some players alone
    (`trackviz.annealing`)."""

    match: sc.Match
    events: pd.DataFrame
    phases: pd.DataFrame
    frames: pd.DataFrame
    players: pd.DataFrame
    joints: pd.DataFrame
    av: avatar.Avatar
    rests: list
    library: strides.Library
    lays: list = field(default_factory=list)
    kits: dict = field(default_factory=dict)
    search: object | None = None
    sets: list = field(default_factory=list)
    turf: Executor | None = None


def runs(frames: pd.DataFrame, players: pd.DataFrame) -> list[tuple[int, int]]:
    """(first, last) tracking frame of every unbroken run of frames with the same 22 in one
    period: a substitution starts a new run, since a window draws a fixed set of players."""
    ids = players.sort_values(["frame_id", "player_id"]).groupby("frame_id").player_id.agg(tuple)
    f = ids.index.to_numpy()
    period = frames.set_index("frame_id").period.reindex(f).to_numpy()
    code = pd.factorize(ids)[0]
    cut = np.flatnonzero((np.diff(f) != 1) | (np.diff(period) != 0) | (np.diff(code) != 0)) + 1
    return [(int(g[0]), int(g[-1])) for g in np.split(f, cut)]


def windows(spans: list[tuple[int, int]]) -> list[tuple[int, int, int, int, int]]:
    """(inside first, inside last, build first, build last, run's last frame) of each window: a
    run in equal pieces of at most WINDOW_F frames, each built with OVERLAP_F more either side."""
    out = []
    for a, b in spans:
        edges = np.linspace(a, b + 1, -(-(b - a + 1) // WINDOW_F) + 1).round().astype(int).tolist()
        for s, e in zip(edges[:-1], [x - 1 for x in edges[1:]]):
            out.append((s, e, max(a, s - OVERLAP_F), min(b, e + OVERLAP_F), b))
    return out


def rests(m: sc.Match, frames: pd.DataFrame, ph: pd.DataFrame, marks: pd.DataFrame) -> list:
    """(goal frame, arrival frame, kick-off frame, rest point) for each goal: from the frame the
    shot reaches the goal mouth, its tracked point furthest along the attack in the second after
    the goal, the ball eases into a rest on the turf REST_BEHIND_M inside the goal, across it
    where it reached the goal mouth, kept within the posts, and holds there until play restarts
    or, first, the tracking loses the ball.
    A goal is marked on the shot's frame, so the way in waits for the ball to get there and the
    shot's flight leaves the boot as it is. The restart is the first frame a phase covers after
    the frames no phase covers that follow the goal, since the scoring phase itself runs on for
    a dozen frames past it."""
    lookup, _ = phases.frame_lookup(ph)
    ball = frames.set_index("frame_id")[["ball_x", "ball_y"]]
    last = int(frames.frame_id.max())
    out = []
    for g in marks[marks.kind == "goal"].itertuples():
        f = int(g.frame_start)
        after = ball.loc[f:f + int(sc.FPS)].dropna()
        if after.empty:                          # nothing tracked after it: nothing to hold
            continue
        near = after.ball_x.abs().idxmax()
        side = np.sign(after.ball_x[near])
        y = float(np.clip(after.ball_y[near], -REST_Y_M, REST_Y_M))
        stop = f + 1 + np.flatnonzero(np.r_[lookup[f + 1:], -1] < 0)[0]
        later = np.flatnonzero(lookup[stop:] >= 0)
        kick = stop + int(later[0]) if len(later) else last + 1
        # once the tracking loses the celebration it comes back with the ball on the centre spot
        lost = ball.loc[near:kick, "ball_x"].isna()
        kick = int(lost.idxmax()) if lost.any() else kick
        out.append((f, int(near), int(kick), (side * (m.pitch_length / 2 + REST_BEHIND_M), y,
                                              bd.BALL_RADIUS_M)))
    return out


def ease(k: int) -> np.ndarray:
    """(k,) how much of the later window each of the k pose frames of a join takes, a smooth
    step up from the earlier window's build of them."""
    u = np.arange(1, k + 1) / (k + 1)
    return u * u * (3 - 2 * u)


def join(av: avatar.Avatar, motion: avatar.Motion, n: int, before: dict
         ) -> tuple[np.ndarray, np.ndarray]:
    """The bodies of a window's first pose frames eased in from the window before's own build
    of them: `motion` holds the later build's, frame by frame and `n` to a frame, and `before`
    the earlier one's rotations `rot` (k, n, S, 4), roots `shift` (k, n, 3) and `lift` (k, n).
    The rotations are mixed and rounded as the page receives them, the roots mixed, and each
    body is then set down on the turf again as it is drawn (`Avatar.ground`), at the two
    builds' mixed lift: a body mixed from two builds rests on nothing, and some lay
    centimetres under the turf. Returns the rotations (k, n, S, 4) and the roots (k, n, 3)."""
    k = len(motion) // n
    u = ease(k)[:, None, None]
    a, b = before["rot"][:k], motion.rotation.reshape(k, n, -1, 4)
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    mix = a * (1 - u[..., None]) + b * u[..., None]
    rot = rotations.unpack(rotations.pack(mix / np.linalg.norm(mix, axis=-1, keepdims=True)))
    shift = before["shift"][:k] * (1 - u) + motion.shift.reshape(k, n, 3) * u
    lift = before["lift"][:k] * (1 - u[..., 0]) + motion.lift.reshape(k, n) * u[..., 0]
    mixed = replace(motion, rotation=rot.reshape(k * n, -1, 4), shift=shift.reshape(-1, 3),
                    lift=lift.ravel())
    return rot, av.ground(mixed).shift.reshape(k, n, 3)


def fit(ctx: MatchContext, w: Window) -> dict:
    """`trackviz.viewer.data.window_data` of window `w` on the match's context."""
    return bd.window_data(w, ctx.match, ctx.av, ctx.events, ctx.phases, ctx.joints, ctx.frames,
                          ctx.players, ctx.library)


def ball_part(ctx: MatchContext, win: dict, wb: Window, i0: int, i1: int, t0: int,
              before: np.ndarray | None) -> tuple[np.ndarray, dict, np.ndarray]:
    """What a window's binary holds of its ball, of `win` over `wb` cut to its inside, the pose
    frames i0 to i1 and the tracked ones from t0: the ball on each pose frame in millimetres, at
    rest in the goal after a goal and eased in from `before`, the window before's own over the
    join; what the page and the checks read of it, the offside layer, which is read off it, its
    flights, touches, contacts and kicks; and its own over the pose frames after its inside, for
    the next window. The bodies do not read the ball, so this part can be made again on bodies
    already built (`reball`)."""
    ball_all = win["ball"].copy()
    at = pose.tracking_frame(np.arange(wb.p0, wb.p0 + wb.p))
    flown = np.zeros(wb.p, bool)               # the pose frames whose ball is still on its flight
    flown[i0:i1] = win["on_flight"][i0:i1]
    for _, arrive, kick, rest in ctx.rests:
        on = (at > arrive) & (at < kick)
        if on.any():
            u = np.clip((at[on] - arrive) / (REST_EASE_S * sc.FPS), 0, 1)
            u = u * u * (3 - 2 * u)
            ball_all[on] = ball_all[on] * (1 - u[:, None]) + np.array(rest) * u[:, None]
            flown[on] = False
    drawn = ball_all[i0:i1].copy()
    if before is not None:
        k = min(JOIN_P, len(drawn), len(before))
        flown[i0:i0 + k] = False
        u = ease(k)[:, None]
        drawn[:k] = before[:k] * (1 - u) + drawn[:k] * u
    off = win["offside"]
    law = {k: off[k][i0:i1] for k in ("line", "by", "attack", "setter", "point", "estimated",
                                        "attackers", "held", "played")}
    law["plays"] = [[c - i0, slot] for c, slot in off["plays"] if i0 <= c < i1]
    inside = [fl for fl in win["flights"] if fl[1] >= i0 and fl[0] < i1]
    played = {"offside": law, "flights": bd.flights_data(win["flights"], flown, i0),
              "check": {"touches": [[c - i0, slot, kind] for c, slot, kind in win["touches"]
                                    if i0 <= c < i1],
                        "contacts": [[c - i0, slot, part] for c, slot, part in win["contacts"]
                                     if i0 <= c < i1],
                        "kicks": [[slot, c - i0, f - t0] for slot, c, f in win["kicks"]
                                  if i0 <= c < i1],
                        "flights": bd.flights_data(inside, np.ones(wb.p, bool), i0)}}
    return np.rint(drawn * 1000).astype(np.int32), played, ball_all[i1:min(i1 + JOIN_P, wb.p)]


def window_blob(ctx: MatchContext, s: int, e: int, bs: int, be: int, run_end: int,
                number: int, before: dict | None = None, win: dict | None = None
                ) -> tuple[dict, bytes, dict | None, pd.DataFrame]:
    """Window `number`, tracking frames s to e, built over bs to be and cut to its inside: its
    meta for the index, its binary, its own build of the JOIN_P pose frames after its inside for
    the next window to start on (`before` for that one), None at the end of a run, and its bodies'
    extents on the inside's tracking frames, as the offside layer reads them in 2D
    (`trackviz.offside.extents`). The inside's pose frames reach the next window's first, and its
    tracking one frame past e, so the page reads across the join as within a run. `win` is the
    window over bs to be already fitted (`fit`), else it is fitted here. The context's layers run
    on the inside's tracked frames (`trackviz.viewer.layers.window`) in the context's process for
    them while the window is fitted, or here first, before the fit, with no such process, and with
    them what the page reads to work them out again with players moved, the binary's `in_` arrays
    and its `inputs` (`trackviz.viewer.moved.window`). The binary's `extent` is each body's
    hindmost and foremost x that Law 11 counts, in centimetres on every pose frame, held line or
    not, so the page can read the line again on a frame with a player moved, whose body goes with
    him (`trackviz.offside`). Its `check` carries what
    docs/prototypes/viewer3d/check_realism.py reads of the inside beyond what the page draws:
    the touches, the contacts with the part of the body each is against, the kicks and the whole
    flights, as built."""
    wb = Window(ctx.match.match_id, bs, be)
    count = min(e + 1, be) - s + 1
    frames = range(s, s + count)
    order = bd.tracking(ctx.match, wb, ctx.frames, ctx.players)[2] if ctx.lays else []
    t_layers = time.perf_counter()
    job = (ctx.turf.submit(on_turf.run, ctx.match.match_id, frames, order, ctx.kits)
           if ctx.lays and ctx.turf is not None else None)
    turf = (on_turf.window(ctx.match.match_id, frames, ctx.lays, order, ctx.kits)
            if ctx.lays and job is None else ([], {}, None))
    seconds = time.perf_counter() - t_layers
    win = fit(ctx, wb) if win is None else win
    if job is not None:
        turf, seconds = job.result()
    if ctx.lays:
        print(f"{len(ctx.lays)} layers on {count} tracked frames in {seconds:.1f} s"
              f"{' beside the fit' if job is not None else ''}, "
              f"{sum(a.nbytes for a in turf[1].values())} bytes of fields", flush=True)
    ctx.av = win["avatar"]                     # the later windows' correctives go on its basis
    ps = int(np.ceil(pose.pose_frame(s)))
    pe = (int(np.ceil(pose.pose_frame(e + 1))) - 1 if e + 1 <= run_end else
          int(np.floor(pose.pose_frame(e))))
    i0, i1, t0, t1 = ps - wb.p0, pe - wb.p0 + 1, s - bs, min(e + 1, be) - bs + 1
    n = len(win["order"])
    motion = win["motion"]
    q_all = motion.rotation.reshape(wb.p, n, -1, 4)            # the rounded bodies, as drawn
    shift_all = motion.shift.reshape(wb.p, n, 3)
    q, shift = q_all[i0:i1].copy(), shift_all[i0:i1].copy()
    lift_all = motion.lift.reshape(wb.p, n)
    if before is not None:
        k = min(JOIN_P, len(q), len(before["rot"]))
        q[:k], shift[:k] = join(win["avatar"], motion[np.arange(i0 * n, (i0 + k) * n)], n, before)
    rot = rotations.pack(q)
    tail = slice(i1, min(i1 + JOIN_P, wb.p))
    drawn, played, ball_after = ball_part(ctx, win, wb, i0, i1, t0,
                                          None if before is None else before["ball"])
    after = ({"rot": q_all[tail], "shift": shift_all[tail], "ball": ball_after,
              "lift": lift_all[tail]} if e + 1 <= run_end else None)
    last = t1 - t0 - 1
    events = [{**ev, "start": ev["start"] - t0, "end": ev["end"] - t0} for ev in win["events"]
              if ev["end"] - t0 >= 0 and ev["start"] - t0 <= last]
    goals = [{**g, "frame": g["frame"] - t0} for g in win["goals"] if 0 <= g["frame"] - t0 <= last]
    fr = win["frames"]
    meta = {"number": number, "period": int(fr.period.iloc[0]), "f0": s, "frames": t1 - t0,
            "pose_frames": pe - ps + 1, "offset": ps - float(pose.pose_frame(s)),
            "clock0": float(fr.clock_s.iloc[t0]), "players": [int(p) for p in win["order"]],
            "proportions": np.round(motion.proportions[:n], 5).tolist(),
            "corrective_scale": win["corrective_scale"].tolist(),
            "end": e + 1 if e + 1 <= run_end else e, "build": [bs, be]}
    arrays = {"shift": np.rint(shift * 1e4).astype(np.int32),
              "correctives": win["correctives"][i0:i1],
              "measured": win["measured"][i0:i1].astype(np.uint8),
              "xy": np.rint(win["xy"][t0:t1] * 100).astype(np.int16),
              "speed": np.rint(np.nan_to_num(win["speed"][i0:i1]) * 100).astype(np.int16),
              "ball": drawn,
              "extent": np.rint(win["extent"][i0:i1] * 100).astype(np.int16)} | turf[1]
    extra = {"events": events, "goals": goals, "layers": turf[0], "inputs": turf[2], **played}
    at = None if ctx.search is None else int(ctx.search.start.frame["frame_id"])
    if at is not None and s <= at <= e:
        extra["search"], found = search_data(ctx.search, at - s, win["order"], ctx.kits, ctx.sets)
        arrays |= found
    blob = pack.encode(meta, arrays, rot, extra)
    bodies = offside.extents(np.arange(s, e + 1), wb.p0, win["extent"], ~win["measured"],
                             win["order"])
    return meta, blob, after, bodies


def stored_bodies(store: Path, number: int, count: int) -> tuple[avatar.Motion, Window, tuple]:
    """The bodies of window `number` of `count` in `store`, off its binary and, for the frames it
    was built over on either side, its neighbours': the motion, the window it was built over and
    its own binary decoded. A body's lift is not in a binary, so the motion has none."""
    mine = pack.decode((store / f"w_{number:03d}.bin").read_bytes())
    wb, n = Window(0, *mine[0]["build"]), len(mine[0]["players"])
    parts = {}
    for i in (number - 1, number + 1, number):
        path = store / f"w_{i:03d}.bin"
        if not 0 <= i < count or not path.exists():
            continue
        meta, a, rot, _ = mine if i == number else pack.decode(path.read_bytes())
        if meta["players"] != mine[0]["players"] or meta["period"] != mine[0]["period"]:
            continue
        p = meta["pose_frames"]
        k = int(np.ceil(pose.pose_frame(meta["f0"]))) - wb.p0 + np.arange(p)
        on = np.flatnonzero((k >= 0) & (k < wb.p))
        codes = a["correctives"] * np.array(meta["corrective_scale"], np.float32)
        parts[i] = (k[on], rot[on], a["shift"].reshape(p, n, 3)[on] / 1e4,
                    np.tile(np.array(meta["proportions"]), (len(on), 1, 1)),
                    a["measured"][on].astype(bool), codes[on])
    out = None
    for k, *values in parts.values():
        out = out or [np.zeros((wb.p, *v.shape[1:]), v.dtype) for v in values] + [
            np.zeros(wb.p, bool)]
        for whole, part in zip(out, values):
            whole[k] = part
        out[-1][k] = True
    assert out[-1].all(), f"window {number}: {(~out[-1]).sum()} pose frames with no stored body"
    rot, shift, prop, measured, codes = (v.reshape(wb.p * n, *v.shape[2:]) for v in out[:-1])
    return avatar.Motion(rot, shift, prop, measured, codes), wb, mine


def reball(match_id: int, store: Path, out: Path, numbers: Sequence[int] | None = None,
           device: str | None = None) -> None:
    """The ball, and the offside reading taken off it, of the windows of a whole match in `store`
    made again by the code as it stands on the bodies as built, with nothing fitted, into `out`:
    every other array of a window goes over as it is. `numbers` are the windows to make, all when
    None, each with the one before it made first for their join."""
    m, av = sc.read_match(match_id), kit.dress(avatar.Avatar.build(device))
    av = av.with_correctives(np.load(store / "basis.npy").astype(np.float32))
    ev, ph = sc.read_events(match_id), sc.read_phases(match_id)
    frames, players = cache.load(match_id, "frames"), cache.load(match_id)
    ctx = MatchContext(m, ev, ph, frames, players, None, av,
                       rests(m, frames, ph, timeline.timeline(m, ph, ev)), None)
    count = len(list(store.glob("w_*.bin")))
    out.mkdir(parents=True, exist_ok=True)
    before, done = None, None
    for number in (range(count) if numbers is None else numbers):
        t = time.perf_counter()
        motion, wb, (meta, *_) = stored_bodies(store, number, count)
        wb = replace(wb, match_id=match_id)
        fr, _, order, xy, ball = bd.tracking(m, wb, frames, players)
        assert [int(p) for p in order] == meta["players"]
        pp = ev[(ev.frame_end >= wb.f0) & (ev.frame_start <= wb.f1)
                & (ev.event_type == "player_possession")].sort_values(["frame_start", "event_id"])
        win = bd.ball_on_bodies(av, motion, wb, m, pp, ph, frames, (fr, order, xy, ball))
        i0 = int(np.ceil(pose.pose_frame(meta["f0"]))) - wb.p0
        carry = before if done is not None and done == (number - 1, meta["f0"]) else None
        drawn, played, after = ball_part(ctx, win, wb, i0, i0 + meta["pose_frames"],
                                         meta["f0"] - wb.f0, carry)
        name = f"w_{number:03d}.bin"
        write_atomic(out / name, pack.swap((store / name).read_bytes(), {"ball": drawn}, played))
        before, done = after, (number, meta["end"])
        print(f"window {number}: its ball again in {time.perf_counter() - t:.1f} s", flush=True)


def search_data(suggestion: object, at: int, order: Sequence[int], kits: dict,
                sets: Sequence = ()) -> tuple[dict, dict[str, np.ndarray]]:
    """An annealing's search (`trackviz.annealing.Suggestion`) on tracked frame `at` of the window,
    as the page plays it: the frame it started from and each step that found a new best, the last
    of them the suggestion, as `trackviz.viz.video.search` plays them, each with the players it
    has moved where `Suggestion.at` puts them, [slot, x, y], and each objective's value on the
    frame as it was and at that step; the searches that move some players alone, `sets`
    (`trackviz.annealing.apart`), each with who, where to and the same values; and the first
    objective's layer run on each of those frames, the steps' and then the sets', with the arrays
    its fields travel in."""
    from ..annealing import LIMIT_M
    from ..viz.video import STEP_S
    from ..whatif import move
    s = suggestion
    best = sorted({int(k) for k in s.steps.loc[s.steps["best"], "iteration"]})
    frames = [s.start, *(s.at(k) for k in best)]
    slot = {int(p): i for i, p in enumerate(order)}

    def said(notes: dict) -> list:
        return [[what, [list(line) for line in lines]] for what, lines in notes.items()]

    steps = []
    for k, c in zip([0, *best], frames):
        p = c.players.set_index("player_id")
        moved = [[slot[int(i)], round(float(p.at[i, "x"]), 3), round(float(p.at[i, "y"]), 3)]
                 for i in sorted(c.moved) if int(i) in slot]
        steps.append({"k": k, "moved": moved, "notes": said(s.notes(c, f"At step {k}"))})
    apart = [{"who": [slot[p] for p in a.players], "at": len(frames) + i, "notes": said(a.notes),
              "moved": [[slot[p], round(x, 3), round(y, 3)] for p, (x, y) in a.to.items()]}
             for i, a in enumerate(sets)]
    own = s.objectives[0]
    rows, arrays = on_turf.export(
        [*frames, *(move(s.start, a.to) if a.to else s.start for a in sets)], [own.layer()],
        order, kits, prefix="S")
    return {"frame": at, "objective": own.words, "limit_m": LIMIT_M, "step_s": STEP_S,
            "steps": steps, "sets": apart, "layers": rows}, arrays


def to_time(windows_meta: list[dict], frame: int) -> float:
    """The page's clock, seconds of drawn play from the kick-off, at a tracking frame; a frame in a
    gap reads the next window's start."""
    for w in windows_meta:
        if frame <= w["end"]:
            return w["t0"] + max(frame - w["f0"], 0) / sc.FPS
    return windows_meta[-1]["t0"] + windows_meta[-1]["dur"]


def index(ctx: MatchContext, metas: list[dict], blobs: list, folder: str | None) -> dict:
    """The page's index of the match: a title, what `trackviz.viewer.data.match_data` gives once,
    every player who plays, the windows in order with where each sits on the page's clock, and
    the timeline: the periods, the goals and substitutions as marks, and the phases as bands by
    team; and the layers' names, themes and lines in the panel (`trackviz.viewer.layers.panel`).
    A single window with a goal in it is titled for its scorer, else the match for its two
    teams. The windows are inline with no `folder`, else read from it beside the page."""
    t = 0.0
    for meta, blob in zip(metas, blobs):
        meta["t0"], meta["dur"] = round(t, 2), (meta["end"] - meta["f0"]) / sc.FPS
        meta["file"] = None if folder is None else f"{folder}/w_{meta['number']:03d}.bin"
        meta["inline"] = base64.b64encode(blob).decode() if folder is None else None
        t += meta["dur"]
    marks = timeline.timeline(ctx.match, ctx.phases, ctx.events)
    sides = {v: k for k, v in ctx.match.team_ids.items()}
    clock = ctx.frames.set_index("frame_id").clock_s
    first, last = metas[0]["f0"], metas[-1]["end"]
    within = marks[marks.frame_start.between(first, last)]

    def mark(r: object) -> dict:
        return {"t": round(to_time(metas, int(r.frame_start)), 2), "kind": r.kind,
                "side": sides.get(r.team_id), "label": r.label,
                "clock": float(clock.get(int(r.frame_start), np.nan)),
                "period": int(ctx.frames.set_index("frame_id").period.get(int(r.frame_start), 0))}

    bands = [{"t0": round(to_time(metas, int(r.frame_start)), 2),
              "t1": round(to_time(metas, int(r.frame_end)), 2), "side": sides.get(r.team_id)}
             for r in within[within.kind == "phase"].itertuples()]
    ids = sorted({p for m in metas for p in m["players"]})
    once = bd.match_data(ctx.match, ctx.av)
    periods = []
    for p in sorted({m["period"] for m in metas}):
        ws = [m for m in metas if m["period"] == p]
        periods.append({"period": p, "t0": ws[0]["t0"], "t1": ws[-1]["t0"] + ws[-1]["dur"]})
    scored = within[within.kind == "goal"]
    title = (f"{scored.label.iloc[0].split()[-1]}'s goal" if len(metas) == 1 and len(scored) else
             f"{once['match']['home']} v {once['match']['away']}")
    before = marks[(marks.kind == "goal") & (marks.frame_start < first)].team_id.map(sides)
    return {"title": title, **once, "players": bd.player_rows(ctx.match, ids), "windows": metas,
            "periods": periods, "bands": bands,
            "score0": [int((before == "home").sum()), int((before == "away").sum())],
            "marks": [mark(r) for r in within[within.kind != "phase"].itertuples()],
            "drawing": on_turf.drawing(), "panel": on_turf.panel([lay.name for lay in ctx.lays]),
            "events": event_list(ctx, metas, ids), "presets": provider_filters(ctx, first, last),
            "ports": ported(ctx.match), "kit_marks": on_turf.kit_marks(ctx.kits)}


def ported(match: sc.Match) -> dict:
    """What each port reads once per match (`trackviz.viewer.ports.static`), every ported layer
    built as the page builds it (`trackviz.viewer.layers.built`)."""
    return {lay.name: ports.static(lay, match) for lay in on_turf.built(list(ports.PORTED))}


def again(path: Path) -> None:
    """The page at `path` written again on the package's page.html as it stands, with its
    windows' inputs for a moved frame and its ports' constants made again by the code as it
    stands (`trackviz.viewer.moved.window`, `ported`), nothing fitted and everything else as
    built: after a change to page.html or to a port. A whole match's windows are written again in
    the folder beside the page, a window's inline."""
    from ..scene import Scene
    data = pack.page_data(path)
    match_id = data["match"]["id"]
    scene = Scene.load(match_id)
    for meta in data["windows"]:
        target = path.parent / meta["file"] if meta["file"] else None
        blob = target.read_bytes() if target else base64.b64decode(meta["inline"])
        head = pack.header(blob)["meta"]
        frames = range(head["f0"], head["f0"] + head["frames"])
        arrays, inputs = moved.window([scene.at(f) for f in frames], head["players"])
        blob = pack.swap(blob, arrays, {"inputs": inputs})
        if target is not None:
            write_atomic(target, blob)
        else:
            meta["inline"] = base64.b64encode(blob).decode()
    m = sc.read_match(match_id)
    data |= {"ports": ported(m), "drawing": on_turf.drawing(),
             "kit_marks": on_turf.kit_marks(kitcolours.match_kits(m.sheet, style.avoid(PALETTE)))}
    write_page(path, data)


def event_list(ctx: MatchContext, metas: list[dict], players: list[int]) -> dict:
    """Every dynamic event of the page's stretch for its lists of clips, which have to reach a play
    in a window not opened yet: a row an event that starts on a frame the page draws, in order,
    its values as EVENT_COLUMNS names them. Its type and its kind, a possession's the way it ended
    and any other's subtype, are places in `types` and `kinds`; its player and the other one, who a
    pass is played to, who is pressed or who has the ball while an option or a run is on, places in
    the page's players, -1 for no one. `missing` is [type, kind, how many] of those that start
    where the tracking has no player, which the page's clock skips, so a list can say what it
    leaves out."""
    e = ctx.events[ctx.events.event_type.isin(bd.FACTS)
                   & ctx.events.frame_start.between(metas[0]["f0"], metas[-1]["end"])]
    e = e.sort_values(["frame_start", "event_id"])
    kind = e.event_subtype.where(e.event_type != "player_possession", e.end_type).fillna("other")
    types, kinds = list(bd.FACTS), sorted(kind.unique())
    e = e.assign(type_at=e.event_type.map(types.index), kind_at=kind.map(kinds.index))
    f = e.frame_start.to_numpy(int)
    starts = np.array([w["f0"] for w in metas])
    at = np.searchsorted(starts, f, side="right") - 1
    drawn = f < np.array([w["f0"] + w["frames"] for w in metas])[at]
    missing = [[*k, int(n)] for k, n in e[~drawn].groupby(["type_at", "kind_at"]).size().items()]
    e, at, f = e[drawn], at[drawn], f[drawn]
    place = {p: i for i, p in enumerate(players)}

    def who(ids: pd.Series) -> list:
        return [place.get(int(v), -1) if pd.notna(v) else -1 for v in ids]

    def yes(flag: pd.Series) -> list:
        return flag.fillna(False).astype(int).tolist()

    off_ball = e.event_type.isin(["passing_option", "off_ball_run"])
    clock = ctx.frames.set_index("frame_id").clock_s.reindex(f).to_numpy(float)
    columns = [e.event_id.astype(str),
               np.round(np.array([w["t0"] for w in metas])[at] + (f - starts[at]) / sc.FPS, 1)
               .tolist(),
               ((e.frame_end - e.frame_start) / sc.FPS).round(1).tolist(),
               e.type_at.tolist(), e.kind_at.tolist(), who(e.player_id),
               who(e.player_in_possession_id.where(off_ball, e.player_targeted_id)),
               np.floor(clock).astype(int).tolist(), e.period.astype(int).tolist(),
               e.furthest_line_break.fillna("").astype(str),
               yes(e.received | e.pass_outcome.eq("successful")), yes(e.lead_to_goal)]
    return {"columns": list(EVENT_COLUMNS), "types": types, "kinds": kinds, "missing": missing,
            "rows": [list(r) for r in zip(*columns)]}


def provider_filters(ctx: MatchContext, first: int, last: int) -> list[dict]:
    """Each of the provider's filters (`trackviz.presets`) that keeps an event of the frames
    `first` to `last`: its name, words, credit, the type of event it filters and the ids of those
    it keeps there, selected over the whole match's events, as the figure's presets read them."""
    e = unmirror(ctx.events)
    inside = e[(e.frame_end >= first) & (e.frame_start <= last)]
    out = []
    for p in presets.PRESETS.values():
        kept = inside[inside.event_id.isin(p.select(e))]
        if len(kept):
            out.append({"name": p.name, "words": p.words, "type": p.event_type,
                        "credit": p.credit(), "ids": kept.event_id.astype(str).tolist()})
    return out


def load(match_id: int, basis: Path | None = None, device: str | None = None,
         names: Sequence[str] = ()) -> MatchContext:
    """The match's context; its avatar on the correctives `basis` when that file is given and
    there, and on `device`, the GPU if there is one when none is given; the registered layers
    `names` drawn by output type."""
    m = sc.read_match(match_id)
    ev, ph = sc.read_events(match_id), sc.read_phases(match_id)
    frames = cache.load(match_id, "frames")
    av = kit.dress(avatar.Avatar.build(device))
    if basis is not None and basis.exists():
        av = av.with_correctives(np.load(basis).astype(np.float32))
    return MatchContext(m, ev, ph, frames, cache.load(match_id), pose.load_joints(match_id), av,
                        rests(m, frames, ph, timeline.timeline(m, ph, ev)),
                        strides.Library.load(), on_turf.built(names),
                        kitcolours.match_kits(m.sheet, style.avoid(PALETTE)))


def write_page(path: Path, data: dict) -> None:
    """The package's page.html, with the palette's tokens in its :root (`style.css`), each role's
    muted colour beside its own as --muted-<role> (`style.muted`), the ports' scripts in their
    place (`trackviz.viewer.ports.files`) and `data` inlined, written to `path`."""
    page = PAGE.read_text()
    assert page.count("__DATA__") == 1 and page.count("/* __PALETTE__ */") == 1
    assert page.count("/* __PORTS__ */") == 1
    assert page.count(pack.DATA_TAG + "__DATA__") == 1, "pack.page_data reads it back by this tag"
    text = json.dumps(data, separators=(",", ":"))
    muted = [f"--muted-{r.replace('_', '-')}: {c};" for r, c in style.muted(PALETTE).roles.items()]
    tokens = "\n".join([style.css(PALETTE), *muted]).replace("\n", "\n    ")
    scripts = "\n".join(f.read_text() for f in ports.files())
    path.write_text(page.replace("/* __PALETTE__ */", tokens).replace("/* __PORTS__ */", scripts)
                    .replace("__DATA__", text))
    print(f"{path.name} written, {len(text) / 1e6:.2f} MB inline")


def write_atomic(target: Path, data: bytes) -> None:
    """`data` into `target` through a temporary file of its own, then the atomic replace: no reader
    sees half a file and no two writers share one."""
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def saved(save: Callable, *args: object, **arrays: np.ndarray) -> bytes:
    """What numpy's `save` or `savez` writes, as bytes."""
    buffer = io.BytesIO()
    save(buffer, *args, **arrays)
    return buffer.getvalue()


def check(ctx: MatchContext, spans: list[tuple[int, int]]) -> None:
    """The longest run's middle window built alone against the same frames in a build of twice
    WINDOW_F around it: how far the rotations, the roots and the ball part. On a graphics card
    the window alone goes first, and the longer build only if the card holds the window's peak
    scaled by the frames, its fixed part scaled too, so the guess errs towards stopping: a build
    that outgrows the card need not stop with an error, and it can take the machine down."""
    import torch
    a, b = max(spans, key=lambda r: r[1] - r[0])
    s, e = a + WINDOW_F, a + 2 * WINDOW_F - 1
    assert b >= a + 3 * WINDOW_F, "the longest run is too short to check inside it"
    alone, around = (s - OVERLAP_F, e + OVERLAP_F), (s - WINDOW_F // 2, e + WINDOW_F // 2)
    card = ctx.av.device
    if card.type == "cuda":
        torch.cuda.reset_peak_memory_stats(card)
    _, one, _, _ = window_blob(ctx, s, e, *alone, b, 0)
    if card.type == "cuda":
        need = (torch.cuda.max_memory_reserved(card) * (around[1] - around[0] + 1)
                / (alone[1] - alone[0] + 1))
        held = torch.cuda.get_device_properties(card).total_memory
        if need > held:
            raise SystemExit(f"the check stops before its longer build, frames {around[0]}-"
                             f"{around[1]}: at the window's own peak it needs some "
                             f"{need / 2**30:.1f} GiB of the card's {held / 2**30:.1f}")
    _, long, _, _ = window_blob(ctx, s, e, *around, b, 0)
    (_, x, q1, _), (_, y, q2, _) = pack.decode(one), pack.decode(long)
    turn = np.degrees(2 * np.arccos(np.clip(np.abs((q1 * q2).sum(-1)), 0, 1)))
    root = np.linalg.norm(x["shift"] - y["shift"], axis=-1) / 1e4
    ball = np.linalg.norm(x["ball"] - y["ball"], axis=-1) / 1e3
    print(f"window {s}-{e} alone against inside {s - WINDOW_F // 2}-{e + WINDOW_F // 2}: bone "
          f"turn median {np.median(turn):.3f}, p99 {np.percentile(turn, 99):.2f}, max "
          f"{turn.max():.2f} deg; root median {np.median(root) * 100:.2f}, max "
          f"{root.max() * 100:.2f} cm; ball max {ball.max() * 100:.2f} cm")


def build(match_id: int, out: Path, window: tuple[int, int] | None = None,
          first: int | None = None, part: str | None = None, device: str | None = None,
          data: Path | None = None, verify: bool = False,
          names: Sequence[str] | None = None, suggest: int | None = None,
          objective: str = "danger") -> None:
    """The page of `window`, tracking frames (first, last) of one run, inline at `out`, with the
    checks' JSON of the same fit at `data` if given; or, with no window, of the whole match, its
    windows in the folder named after `out`, and once every window is built their bodies'
    extents in the cache (`write_extents`). `first` builds only the first windows; `part`, "i/k",
    only the runs whose number is i modulo k, for k processes at once, and a later run with no
    part writes the page; `verify` builds a window against a longer build (`check`) and writes
    nothing. `names` are the registered layers the page draws by output type, when None every
    layer of one frame it does not draw its own way (`trackviz.viewer.layers.default`), run in a
    process of their own beside each window's fit (`trackviz.viewer.layers.start`). `suggest`, a
    tracking frame, runs an annealing there on `objective` (`trackviz.annealing.suggest`, with the
    `models` extra), and one for each set of up to SETS players (`annealing.apart`), which the
    window holding that frame carries: the first played step by step, the others as they end."""
    out = Path(out)
    store = out.with_suffix("")
    basis = store / "basis.npy"
    if part and not basis.exists():
        raise SystemExit(f"--part shares {basis}: build the first window alone first (--first 1)")
    t0 = time.perf_counter()
    names = () if verify else on_turf.default() if names is None else names
    search, sets = None, []
    if suggest is not None:
        # before the avatar and the pose are loaded, which the searches' processes have no room for
        from .. import annealing
        from ..scene import Scene
        search = annealing.suggest(Scene.load(match_id).at(suggest), objective)
        sets = annealing.apart(match_id, suggest, objective, SETS)
        print(f"{len(sets) + 1} searches on frame {suggest} in {time.perf_counter() - t0:.1f} s")
    ctx = load(match_id, None if window else basis, device, names)
    ctx.search, ctx.sets = search, sets
    spans = runs(ctx.frames, ctx.players)
    print(f"{len(spans)} runs, loaded in {time.perf_counter() - t0:.1f} s")
    if verify:
        check(ctx, spans)
        return
    todo = ([(window[0], window[1], window[0], window[1], window[1])] if window else
            windows(spans)[:first])
    ends = sorted({w[4] for w in todo})
    shared = tuple(map(int, part.split("/"))) if part else None
    if not window:
        store.mkdir(exist_ok=True)
    ctx.turf = on_turf.start(names) if ctx.lays else None
    metas, blobs, before = [], [], None
    for number, (s, e, bs, be, run_end) in enumerate(todo):
        if shared and ends.index(run_end) % shared[1] != shared[0]:
            continue
        t1 = time.perf_counter()
        carry = before if metas and metas[-1]["end"] == s else None
        path, tail = store / f"w_{number:03d}.bin", store / f"tail_{number:03d}.npz"
        # a window whose binary is there is done: its tail, for the next join, and its bodies'
        # extents are written first
        if (not window and path.exists() and (e + 1 > run_end or tail.exists())
                and extents_of(store, number).exists()):
            blob = path.read_bytes()
            meta = pack.header(blob)["meta"]
            before = dict(np.load(tail)) if tail.exists() else None
        else:
            win = None
            if window and data is not None:
                win = fit(ctx, Window(match_id, bs, be))
                write_atomic(Path(data), json.dumps(bd.as_json(
                    Window(match_id, bs, be), ctx.match, win,
                    bd.match_data(ctx.match, win["avatar"])), separators=(",", ":")).encode())
                print(f"{Path(data).name} written")
            meta, blob, before, bodies = window_blob(ctx, s, e, bs, be, run_end, number, carry,
                                                     win)
            if not window:
                if not basis.exists():
                    write_atomic(basis, saved(np.save, ctx.av.basis.cpu().numpy()
                                              .astype(np.float16)))
                if before is not None:
                    write_atomic(tail, saved(np.savez, **before))
                cache.write(bodies, extents_of(store, number))
                write_atomic(path, blob)
        metas.append(meta)
        blobs.append(blob)
        print(f"window {number + 1} of {len(todo)}: frames {s}-{e}, {len(blob) / 1e6:.2f} MB, "
              f"{time.perf_counter() - t1:.1f} s", flush=True)
    if ctx.turf is not None:
        ctx.turf.shutdown()
    if shared:
        print(f"part {part} done in {time.perf_counter() - t0:.1f} s")
        return
    write_page(out, index(ctx, metas, blobs, None if window else store.name))
    total = sum(len(b) for b in blobs)
    print(f"{len(todo)} windows, {total / 1e6:.1f} MB of windows; "
          f"{time.perf_counter() - t0:.1f} s in all")
    if not window and first is None:
        write_extents(match_id, store, len(todo))


def extents_of(store: Path, number: int) -> Path:
    """Where window `number` of a whole match keeps its bodies' extents on its tracking frames."""
    return store / f"bodies_{number:03d}.parquet"


def write_extents(match_id: int, store: Path, count: int) -> None:
    """The whole match's bodies' extents, every window's in order, into the cache the offside
    layer reads them from (`Scene.bodies`), stamped with the tracking and the pose they were built
    from (`pose.body_sources`)."""
    table = pd.concat([pd.read_parquet(extents_of(store, i)) for i in range(count)],
                      ignore_index=True).sort_values(["frame_id", "player_id"], ignore_index=True)
    assert not table.duplicated(["frame_id", "player_id"]).any()
    target = cache.path("bodies", match_id)
    cache.write(table, target, cache.stamp(pose.body_sources(match_id)))
    print(f"{target.name} written: {len(table)} rows on {table.frame_id.nunique()} tracking "
          f"frames, {table.imputed.mean():.1%} imputed")
