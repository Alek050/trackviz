"""A window of a match as the 3D viewer draws it (`window_data`), and one window's as one JSON
(`build`), which the viewer's checks read.

A window is a stretch of one run of tracked frames (`trackviz.viewer.Window`);
`trackviz.viewer.page` builds the page of a window or of a whole match from these. The JSON carries
the match, its kits and players; the avatar (`trackviz.avatar`: its mesh, the kit's regions and
surfaces from `trackviz.kit`, where the number goes, the skeleton) and its motion, every player on
every pose frame, fitted to the pose or estimated where there is none; the tracking; the ball as
drawn, against the body at each contact, with its flights in closed form (`flights_data`), which
the page draws it from; the events and the goals; and the offside positions read off the bodies
as drawn. Everything in the page that meets a body meets the one on screen.
"""
import base64
import gzip
import io
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from importlib.resources import files
from typing import NamedTuple

import numpy as np
import pandas as pd
import PIL.Image
import torch
from scipy.ndimage import gaussian_filter1d

from .. import (avatar, ball as flight, cache, kit, kitcolours, offside, phases, pose, strides,
                style, timeline, vision)
from ..io import skillcorner as sc
from ..offside import BALL_RADIUS_M, FREE_KICKS, HOLDS, TOUCH_ENDS
from ..viz.canvas import chips
from . import PALETTE, Window

SEARCH = round(0.2 * pose.POSE_FPS)             # pose frames either side of a touch's event frame
# The tracking's change of the ball's velocity at a touch is looked for within WIDE tracking
# frames of a kick's event and NARROW of a reception's: it falls up to three from the boot's
# swing. A touch no event lists needs the tracked ball within REACH_M of where the player
# stands, on the turf and in the air, what holds 95% of the events' kicks on the turf and 90% of
# their headers (docs/research/checks/render3d_contacts.txt). A boot up at VOLLEY of the ball's
# height or more, set by eye, takes a ball in the air as a volley.
WIDE, NARROW = round(0.5 * sc.FPS), round(0.2 * sc.FPS)
REACH_M, VOLLEY = (2.8, 3.7), 0.5
# Heads are sampled every HEAD_STEP-th vertex. The ball keeps clear of every body within NEAR_M
# of where it is drawn and is set against a body clear of the others within BESIDE_M of it; a
# body is read off every BODY_STEP-th vertex and its boots whole, and one within BESIDE_M of the
# ball off every vertex within CLOSE_M of it, where the tracking has the ball and then, up to
# REFITS times, where its flight as fitted still enters one. A boot's toucher is no obstacle for
# OWN_FRAMES either side of his touch, his body and the tracking's ball disagreeing there by up
# to a metre, and a ball drawn round his feet is eased over EASE frames.
HEAD_STEP, NEAR_M, BESIDE_M, CLOSE_M, BODY_STEP, OWN_FRAMES, EASE = 4, 3.5, 1.5, 0.6, 6, 2, 2
REFITS = 2
# A goalkeeper's hands (`holds`): his penalty area's depth and half its width (Law 1), the tracked
# height a ball on the turf stays under, what a held one keeps over for half of a possession of
# LONG_S or more, and how long before a kick from his hands he lets the ball go. The heights
# split the keepers' possessions of the two pose matches, the ones the provider ends in a pass by
# hand or that a defender wins back from those a team-mate's pass starts.
AREA_M, ON_TURF_M, HELD_Z_M, LONG_S, DROP_S = (16.5, 20.16), 0.15, 0.45, 1.0, 0.4
# Out of play, a ball no one stands within ALONE_M of is on its own, and one whose flight the
# stop cuts takes STOP_S to come onto the tracking; both set by eye.
ALONE_M, STOP_S = 1.3, 1.0
# How a body with no pose is dressed (`strides.dress`): the frame it is matched in, how many pose
# frames a donor is followed, and whether the donors are the player's own bodies, as
# docs/research/checks/render3d_strides.py measures them.
STRIDE, STRIDE_OWN = {"frame": "travel", "period": 12}, False
LOGO = str(files("trackviz") / "brand" / "trackviz-logo-horizontal-on-dark.png")
# The int16 of a slot with no reading in `front`, which docs/research/checks/render3d_devices.py
# compares between two builds; the page reads the bodies' whole extents off its windows.
MISSING = -32768
# MHR's pose correctives as the page draws them, their first CORRECTIVES principal directions; how
# near the exact ones they come, on the clip and out of sample, docs/research/checks/mhr_body.py
# measures.
CORRECTIVES = 64
# The basis is read off at most SAMPLE of a window's measured bodies, evenly spread, as many as
# `avatar.compress` reads by default; how near the exact correctives the drawn ones come is
# printed over LOOK of them.
SAMPLE, LOOK = 8192, 1024


def b64(a: np.ndarray) -> str:
    """An array's bytes as base64, as the page's `bytes` reads them."""
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def at_pose(samples: np.ndarray, w: Window) -> np.ndarray:
    """Tracking-frame rows (T, ...) read at every pose frame of the window, (P, ...), as the page
    reads them between frames."""
    return strides.catmull_rom(samples, pose.tracking_frame(np.arange(w.p0, w.p0 + w.p)) - w.f0)


def tracking(match: sc.Match, w: Window, frames: pd.DataFrame | None = None,
             players: pd.DataFrame | None = None
             ) -> tuple[pd.DataFrame, pd.DataFrame, list, np.ndarray, np.ndarray]:
    """The window's frames and player rows, the players in page order (home then away, by shirt
    number), their positions (T, N, 2) and the ball (T, 3), in metres; from the match's cached
    tables, or from `frames` and `players` when the caller holds them."""
    frames = cache.load(w.match_id, "frames") if frames is None else frames
    players = cache.load(w.match_id) if players is None else players
    fr = frames[frames.frame_id.between(w.f0, w.f1)].sort_values("frame_id").reset_index(drop=True)
    pl = players[players.frame_id.between(w.f0, w.f1)]
    assert (fr.frame_id.diff().dropna() == 1).all() and fr.period.nunique() == 1
    roster = match.roster.set_index("player_id")
    order = sorted(pl.player_id.unique(),
                   key=lambda p: (roster.team[p] != "home", int(roster.jersey_number[p])))
    slot = pl.player_id.map({p: i for i, p in enumerate(order)}).to_numpy()
    xy = np.full((len(fr), len(order), 2), np.nan)
    xy[(pl.frame_id - w.f0).to_numpy(), slot] = pl[["x", "y"]].to_numpy()
    assert not np.isnan(xy).any(), "a player is missing from a frame of the window"
    ball = fr[["ball_x", "ball_y", "ball_z"]].to_numpy(float)
    assert not np.isnan(ball).any()
    return fr, pl, order, xy, ball


def bodies(joints: pd.DataFrame, index: dict, tracked: np.ndarray, w: Window
           ) -> tuple[np.ndarray, ...]:
    """Each pose row's pose frame from the window's first, its page slot, its joints (rows, 29, 3)
    in metres, moved onto the tracking, and the provider's own uncertainty of each joint (rows,
    29), its p90_mae_cm in metres; the rows further than `strides.FAR_M` from their tracked point
    left out, where the player is imputed."""
    body = np.stack([joints[[f"{j}_{a}" for a in "xyz"]].to_numpy(float) for j in pose.JOINTS],
                    axis=1)
    k, n = joints.pose_frame_id.to_numpy() - w.p0, joints.player_id.map(index).to_numpy()
    # The pose file's bodies follow its own player positions, not the tracking's: each is moved
    # onto its tracked point at its pose frame by the mid-hip, or by the mean of its joints where
    # there is no mid-hip.
    hip = body[:, pose.JOINTS.index("midHip"), :2]
    shift = tracked[k, n] - np.where(np.isfinite(hip), hip, np.nanmean(body[..., :2], axis=1))
    moved = np.hypot(*shift.T)
    near = moved <= strides.FAR_M
    print(f"bodies moved onto the tracking: median {np.median(moved):.3f}, max {moved.max():.3f} m;"
          f" {(~np.isfinite(hip[:, 0])).sum()} of {len(moved)} by the joints' mean; "
          f"{(~near).sum()} further than {strides.FAR_M:g} m left out")
    body = body + np.c_[shift, np.zeros(len(shift))][:, None, :]
    err = joints[[f"{j}_err" for j in pose.JOINTS]].to_numpy(float) / 100
    return k[near], n[near], body[near], err[near]


def lend(library: strides.Library | None, k: np.ndarray, n: np.ndarray, body: np.ndarray,
         err: np.ndarray, tracked: np.ndarray, ball: np.ndarray, w: Window, order: list
         ) -> tuple[np.ndarray, ...]:
    """The pose's rows of `bodies` and, after them, a row for each player and pose frame the pose
    gives no body in a stretch (`strides.stretches`): the joints a measured body of `library`
    lends him there (`strides.dress`, as STRIDE and STRIDE_OWN set it), on his tracked point.
    Returns the pose frames, the page slots, the joints, their uncertainties and which rows are
    lent. With no library nothing is lent, and such a player stands in a stance."""
    lent = np.zeros(len(k), bool)
    if library is None:
        return k, n, body, err, lent
    seen = np.zeros(tracked.shape[:2], bool)
    seen[k, n] = True
    measured = np.full((*tracked.shape[:2], len(pose.JOINTS), 3), np.nan)
    measured[k, n] = body
    got = strides.dress(library, tracked, at_pose(ball[:, :2], w), seen, measured, **STRIDE,
                        own=[(w.match_id, p) for p in order] if STRIDE_OWN else None)
    kd, nd = np.nonzero(got.cells)
    donors = library.player[got.donor[kd, nd]]
    print(f"bodies with no pose: {len(kd)} body-frames of {len(np.unique(nd))} players lent the "
          f"joints of {len(np.unique(donors))} players' measured bodies, "
          f"{(donors == np.array(order)[nd]).mean() if len(kd) else 0:.0%} of them their own")
    return (np.r_[k, kd], np.r_[n, nd], np.r_[body, got.joints[kd, nd]],
            np.r_[err, got.err[kd, nd]], np.r_[lent, np.ones(len(kd), bool)])


def facing(xy: np.ndarray, ball: np.ndarray, w: Window) -> np.ndarray:
    """(P, N) the way a body faces on every pose frame where it is lent no stride, radians from
    +x: towards the ball, the typical stance facing it; smoothed over SG_WINDOW pose frames so it
    never snaps."""
    to_ball = at_pose(ball[:, None, :2] - xy, w)
    way = np.unwrap(np.arctan2(to_ball[..., 1], to_ball[..., 0]), axis=0)
    kernel = np.ones(avatar.SG_WINDOW) / avatar.SG_WINDOW
    padded = np.pad(way, ((avatar.SG_WINDOW // 2,) * 2, (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, j], kernel, "valid") for j in range(way.shape[1])], 1)


def avatars(av: avatar.Avatar, k: np.ndarray, n: np.ndarray, body: np.ndarray, err: np.ndarray,
            tracked: np.ndarray, looks: np.ndarray, velocity: np.ndarray,
            basis: np.ndarray | None = None, kicks: list[tuple[int, int]] | None = None,
            lent: np.ndarray | None = None
            ) -> tuple[avatar.Avatar, avatar.Motion, np.ndarray, np.ndarray, np.ndarray]:
    """Every player on every pose frame: fitted where the pose has them, weighed by the provider's
    uncertainty of each joint (`err`) and with the legs kept sharp round each of `kicks`, a
    (page slot, pose frame) per pass, shot or clearance; fitted too, and kept estimated, on the
    rows `lent` flags, whose joints a measured body lends (`lend`); and, where there is neither,
    standing in the clip's stance facing as `looks`. An estimated body is moved out of any
    measured one it would pass through (`give_way`). Every fitted body is on the turf but in a
    flight (`Avatar.flight`), with its feet planted, and rounded as the page receives them:
    the rotations in five bytes a slot (`avatar.quantize`) and MHR's pose correctives on `basis`,
    or on CORRECTIVES components of the window's own measured bodies (`avatar.principal`), the
    codes' scale read off the measured bodies too. No measured body moves with the lent ones:
    those are fitted, flown and planted over their own players' rows after the measured ones, and
    written back on their own rows. Returns the avatar that skins with that basis, the motion, the
    packed rotations, and the correctives' int8 codes (B, K) and scale (K,)."""
    t0 = time.perf_counter()
    lent = np.zeros(len(k), bool) if lent is None else lent
    posed, residual = av.fit(body, n, k, err, kicks=kicks, lent=lent)
    residual = residual[~lent]
    t1 = time.perf_counter()
    still = np.linalg.norm(velocity[k, n], axis=-1) < avatar.STILL_MPS
    stance = av.stance(posed[~lent], still[~lent])
    motion = av.motion(posed, n, k, tracked, looks, stance, velocity)
    n_players, lending = tracked.shape[1], np.unique(n[lent])
    # the rows of the players lent a stride, frame by frame, and the lent ones among them
    theirs = (np.arange(len(tracked))[:, None] * n_players + lending).ravel()
    cells = np.zeros(len(motion), bool)
    cells[(k * n_players + n)[lent]] = True
    flown = cells[theirs]
    motion = av.flight(motion, n_players)
    if lent.any():
        lift = av.flight(motion[theirs], len(lending), flown).lift[flown]
        motion = motion.put(theirs[flown], av.ground(replace(motion[theirs[flown]], lift=lift)))
    motion, pushed = av.give_way(motion, n_players)
    print(f"bodies pushed apart where one trunk went through another, by at most {pushed:.2f} m; "
          f"{(motion.lift > 0).mean():.1%} of body-frames in a flight, the highest "
          f"{motion.lift.max() * 100:.1f} cm over the turf")
    t2 = time.perf_counter()
    motion, change = av.plant(motion, n_players)
    if lent.any():
        part, also = av.plant(motion[theirs], len(lending), flown)
        motion = motion.put(theirs[flown], part[flown])
        print(f"the bodies lent a stride, planted apart: a down sole point travels a mean "
              f"{also['slide_mean_before_m'] * 1000:.1f} mm a frame before, "
              f"{also['slide_mean_after_m'] * 1000:.1f} mm after")
    motion, packed = avatar.quantize(motion)
    t3 = time.perf_counter()
    by = motion.measured if motion.measured.any() else None
    mine = np.flatnonzero(motion.measured) if by is not None else np.arange(len(motion))
    if basis is None:
        basis = avatar.principal(av.correctives(motion[spread(mine, SAMPLE)]), CORRECTIVES)
    codes, scale = av.coded(motion, basis, by)
    av = av.with_correctives(torch.as_tensor(basis.astype(np.float32)))
    motion = av.ground(replace(motion, correctives=codes * scale))
    e = residual * 100
    print(f"fit {t1 - t0:.1f} s on {(~lent).sum()} measured bodies and {lent.sum()} lent a "
          f"stride; keypoint residual to the provider's joints, the measured ones, median "
          f"{np.nanmedian(e):.2f} cm, p95 {np.nanpercentile(e, 95):.2f} cm; measured "
          f"{motion.measured.mean():.1%} of {len(motion.measured)} player-frames")
    c = change
    print(f"plant {t3 - t2:.1f} s: a down sole point travels a mean "
          f"{c['slide_mean_before_m'] * 1000:.1f} mm a frame before, "
          f"{c['slide_mean_after_m'] * 1000:.1f} mm after (RMS "
          f"{c['slide_rms_before_m'] * 1000:.1f} and {c['slide_rms_after_m'] * 1000:.1f}); "
          f"{c['down_share']:.0%} of sole points down; legs turned a median "
          f"{c['turn_median_deg']:.1f} deg, p95 {c['turn_p95_deg']:.1f}; root moved a median "
          f"{c['root_median_m'] * 100:.1f} cm, at most {c['root_max_m'] * 100:.1f}")
    look = spread(mine, LOOK)
    exact = av.correctives(motion[look])
    coef = torch.as_tensor(codes[look] * scale, device=av.device)
    off = (torch.einsum("bk,kvn->bvn", coef, av.basis) - exact).norm(dim=-1).flatten()
    off, size = off.cpu().numpy() * 1000, exact.norm(dim=-1).flatten().cpu().numpy() * 1000
    print(f"correctives {time.perf_counter() - t3:.1f} s, over {len(look)} "
          f"{'measured ' if by is not None else ''}bodies evenly spread: exact, a median "
          f"{np.median(size):.2f} mm and at most {size.max():.0f} mm a vertex; drawn on "
          f"{len(basis)} components, off them by a median {np.median(off):.2f} mm, p99 "
          f"{np.percentile(off, 99):.2f}, at most {off.max():.1f}")
    return av, motion, packed, codes, scale


def spread(rows: np.ndarray, count: int) -> np.ndarray:
    """At most `count` of `rows`, evenly spread over them, the first and the last included."""
    return rows[np.linspace(0, len(rows) - 1, min(count, len(rows))).astype(int)]


def bodies_as_drawn(av: avatar.Avatar, motion: avatar.Motion, n_players: int
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per pose frame and player: the extent along x of the body Law 11 counts (P, N, 2), the
    points at either end of it (P, N, 2, 3), the boots' vertices (P, N, M, 3) and every
    HEAD_STEP-th vertex of the head (P, N, H, 3)."""
    counted = av.counted()
    part = np.array([avatar.segment(j) for j in av.names])[av.index[:, 0].cpu().numpy()]
    head = torch.as_tensor(np.flatnonzero(part == "c_head")[::HEAD_STEP], device=av.device)
    extent, points, boots, heads = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(motion), avatar.CHUNK):
            m = motion[i:i + avatar.CHUNK]
            feet, skin = av.skin(m, boots=True), av.skin(m)
            v = torch.cat([skin[:, counted], feet], 1)
            lo, hi = v[..., 0].argmin(1), v[..., 0].argmax(1)
            ends = torch.stack([v[torch.arange(len(v)), lo], v[torch.arange(len(v)), hi]], 1)
            extent.append(ends[..., 0].cpu().numpy())
            points.append(ends.cpu().numpy())
            boots.append(feet.cpu().numpy())
            heads.append(skin[:, head].cpu().numpy())
    shape = (-1, n_players)
    return (np.concatenate(extent).reshape(*shape, 2), np.concatenate(points).reshape(*shape, 2, 3),
            np.concatenate(boots).reshape(*shape, *boots[0].shape[1:]),
            np.concatenate(heads).reshape(*shape, *heads[0].shape[1:]))


def touches(pp: pd.DataFrame, index: dict, w: Window) -> list[tuple[int, int, str, str]]:
    """(page slot, tracking frame, kind, how) of each touch in the window: a player possession's
    start, a "receive", and its end when it ends in a pass, a shot or a clearance, named so. `how`
    is "header" where the provider marks the possession as a header, "hand" where a goalkeeper's
    ends in a pass by hand, and "" for the rest."""
    mine = pp[pp.player_id.isin(index)]
    how = np.where(mine.is_header.eq(True), "header",
                   np.where(mine.hand_pass.eq(True), "hand", ""))
    start = zip(mine.player_id, mine.frame_start, ["receive"] * len(mine), how)
    end = ((p, f, e, h) for p, f, e, h in zip(mine.player_id, mine.frame_end, mine.end_type, how)
           if e in TOUCH_ENDS)
    return [(index[int(p)], int(f), k, str(h)) for p, f, k, h in (*start, *end)
            if w.f0 <= f <= w.f1]


def kicks_of(touched: list[tuple[int, int, str, str]], w: Window) -> list[tuple[int, int]]:
    """(page slot, pose frame from the window's first) of each pass, shot or clearance of
    `touched`, on its event's frame: where the fit keeps the legs sharp (`avatar.strikes`)."""
    return [(slot, round(float(pose.pose_frame(f))) - w.p0) for slot, f, kind, _ in touched
            if kind in TOUCH_ENDS]


def left_boot(av: avatar.Avatar) -> int:
    """How many of the boots' vertices are the left boot's, which come first."""
    part = np.array([avatar.segment(j) for j in av.names])[av.index[av.boots[2], 0].cpu().numpy()]
    return int(np.char.startswith(part, "l_").sum())


class Bodies(NamedTuple):
    """The bodies as drawn, as the ball reads them (`ball_as_drawn`).

    roots   (P, N, 2) where each body stands across the turf on every pose frame
    boots   (P, N, M, 3) its boots' vertices, the left boot's `left` first
    heads   (P, N, H, 3) every HEAD_STEP-th vertex of its head
    points  reads bodies whole, by pose frame and page slot, (K,) each: every `step`-th vertex
            of each body, every BODY_STEP-th by default, and its boots, (K, M', 3)
    measured  (P, N) whether each body is fitted to the pose there, or every one when None: a
            body with no pose moves on a lent stride, which does not say when he kicked
    grip    reads one body's two hands and its trunk on pose frames (K,): the middle of each hand
            (K, 2, 3) and the trunk's vertices (K, M, 3)
    """

    roots: np.ndarray
    boots: np.ndarray
    left: int
    heads: np.ndarray
    points: Callable[..., np.ndarray]
    measured: np.ndarray | None = None
    grip: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]] | None = None


def drawn_bodies(av: avatar.Avatar, motion: avatar.Motion, n_players: int, boots: np.ndarray,
                 heads: np.ndarray) -> Bodies:
    """The window's bodies for `ball_as_drawn`, from `bodies_as_drawn`'s boots and heads."""
    def points(frames: np.ndarray, slots: np.ndarray, step: int = BODY_STEP) -> np.ndarray:
        rows, out = np.asarray(frames, int) * n_players + np.asarray(slots, int), []
        with torch.no_grad():
            for i in range(0, len(rows), avatar.CHUNK):
                m = motion[rows[i:i + avatar.CHUNK]]
                out.append(torch.cat([av.skin(m)[:, ::step], av.skin(m, boots=True)], 1)
                           .cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1, 3))

    part = np.array([avatar.segment(j) for j in av.names])[av.index[:, 0].cpu().numpy()]
    hands = [np.flatnonzero(part == f"{s}_wrist") for s in "lr"]
    trunk = np.flatnonzero((part == "root") | np.char.startswith(part, "c_spine")
                           | np.char.endswith(part, "_clavicle"))

    def grip(frames: np.ndarray, slot: int) -> tuple[np.ndarray, np.ndarray]:
        rows, palms, body = np.asarray(frames, int) * n_players + slot, [], []
        with torch.no_grad():
            for i in range(0, len(rows), avatar.CHUNK):
                skin = av.skin(motion[rows[i:i + avatar.CHUNK]])
                palms.append(torch.stack([skin[:, h].mean(1) for h in hands], 1).cpu().numpy())
                body.append(skin[:, trunk].cpu().numpy())
        return np.concatenate(palms), np.concatenate(body)

    return Bodies(motion.shift.reshape(-1, n_players, 3)[..., :2], boots, left_boot(av), heads,
                  points, motion.measured.reshape(-1, n_players), grip)


def playing(ph: pd.DataFrame, w: Window) -> np.ndarray:
    """(P,) whether a phase of play covers each pose frame of the window."""
    tf = np.clip(np.rint(pose.tracking_frame(np.arange(w.p0, w.p0 + w.p))).astype(int), w.f0, w.f1)
    lookup, _ = phases.frame_lookup(ph)
    return np.where(tf < len(lookup), lookup[np.minimum(tf, len(lookup) - 1)], -1) >= 0


def carries(pp: pd.DataFrame, index: dict, w: Window) -> list[tuple[int, int, int]]:
    """(page slot, first and last pose frame) of each possession in the window the events mark as
    a carry."""
    def at(f: float) -> int:
        return int(np.clip(round(float(pose.pose_frame(f))) - w.p0, 0, w.p - 1))

    rows = pp[pp.carry.eq(True) & pp.player_id.isin(index)]
    return [(index[int(r.player_id)], at(r.frame_start), at(r.frame_end))
            for r in rows.itertuples()]


def holds(pp: pd.DataFrame, index: dict, w: Window, match: sc.Match, frames: pd.DataFrame
          ) -> list[tuple[int, int, int, str]]:
    """(page slot, first and last pose frame, how it ends) of each stretch of the window a
    goalkeeper has the ball in his hands: "pass" where he throws it, "drop" where he lets it fall
    to kick it and "" where the possession ends on neither.

    The tracking's height does not say it, since a held ball goes from 0.2 to 2 m in it, so the
    Laws do. A keeper handles a ball he wins inside his own penalty area, never one a team-mate
    plays to him (Law 12.2), and having let go of it may not pick it up again, so each possession
    has one such stretch at most, up to its end. It starts with the possession, or, where he meets
    the ball outside the area or on the turf, once he is inside and the ball has left the turf for
    the last time. A possession that ends in a pass by hand has one; any other he wins has one if
    the tracking keeps the ball over HELD_Z_M for half of it or more and LONG_S at least. `frames`
    is the match's tracked frames, read past the window's ends."""
    roster = match.roster.set_index("player_id")
    ball = frames.set_index("frame_id")[["ball_x", "ball_y", "ball_z"]]
    out = []
    for r in pp[pp.player_id.isin(index)].itertuples():
        if roster.position[r.player_id] != "GK":
            continue
        first, last = int(r.frame_start), int(r.frame_end)
        thrown = pd.notna(r.hand_pass) and bool(r.hand_pass)
        b = ball.reindex(range(first, last + 1)).to_numpy(float)
        seen = np.isfinite(b).all(1)
        won = str(r.start_type).endswith("_interception") or r.start_type == "recovery"
        if not seen.any() or not (thrown or (won and (last - first) / sc.FPS >= LONG_S
                                             and np.median(b[seen, 2]) >= HELD_Z_M)):
            continue
        inside = ((np.abs(b[:, 1]) <= AREA_M[1])
                  & (np.abs(b[:, 0]) >= match.pitch_length / 2 - AREA_M[0]))
        if not inside[0] or b[0, 2] <= ON_TURF_M:
            barred = np.flatnonzero(seen & (~inside | (b[:, 2] <= ON_TURF_M)))
            first += int(barred[-1]) + 1 if len(barred) else 0
        how = "pass" if thrown else "drop" if r.end_type == "pass" else ""
        last -= round(DROP_S * sc.FPS) if how == "drop" else 0
        if last - first < 2 or last < w.f0 or first > w.f1:
            continue
        a, c = (int(np.clip(round(float(pose.pose_frame(f))) - w.p0, 0, w.p - 1))
                for f in (first, last))
        if c - a >= 2:
            out.append((index[int(r.player_id)], a, c, how if last <= w.f1 else ""))
    return out


def in_hands(palms: np.ndarray, trunk: np.ndarray) -> np.ndarray:
    """(K, 3) the centre of a ball a player holds on K frames in a row, off the middle of his two
    hands `palms` (K, 2, 3) and his trunk's vertices `trunk` (K, M, 3): between his hands while
    they are together, and tucked against his side by the hand that stays nearer his body once he
    runs with them apart, never inside his trunk."""
    axis = trunk[..., :2].mean(1)
    reach = np.linalg.norm(palms[..., :2] - axis[:, None], axis=-1)
    near = palms[:, reach.mean(0).argmin()]
    apart = np.clip((np.linalg.norm(palms[:, 0] - palms[:, 1], axis=-1) - 0.4) / 0.25, 0, 1)
    apart = gaussian_filter1d(apart, 4, mode="nearest")[:, None]
    aim = (1 - apart) * palms.mean(1) + apart * near
    off = gaussian_filter1d(np.c_[aim[:, :2] - axis, aim[:, 2]], 2, axis=0, mode="nearest")
    size = BALL_RADIUS_M + flight.CLEAR_M

    def clear(off: np.ndarray, inwards: np.ndarray) -> np.ndarray:
        """The ball `off` the trunk's axis, drawn `inwards` towards it but never into it: past
        the furthest of the trunk's skin that way, which is hollow from its axis."""
        out = off.copy()
        for k, (dx, dy, z) in enumerate(off):
            far = max(float(np.hypot(dx, dy)), 1e-6)
            way = np.array([dx / far, dy / far])
            skin = trunk[k] - [*axis[k], z]
            along = skin[:, :2] @ way
            aside = np.square(skin).sum(1) - along ** 2
            on = aside < size ** 2
            seat = (along[on] + np.sqrt(size ** 2 - aside[on])).max() if on.any() else 0.0
            out[k, :2] = max(seat, far - inwards[k]) * way
        return out

    off = gaussian_filter1d(clear(off, BALL_RADIUS_M * apart[:, 0]), 1, axis=0, mode="nearest")
    off = clear(off, np.zeros(len(off)))
    return np.c_[axis + off[:, :2], np.maximum(off[:, 2], BALL_RADIUS_M)]


def ball_as_drawn(ball: np.ndarray, tracked: np.ndarray,
                  touched: list[tuple[int, int, str, str]], carried: list[tuple[int, int, int]],
                  w: Window, in_play: np.ndarray, bodies: Bodies,
                  gripped: Sequence[tuple[int, int, int, str]] = ()
                  ) -> tuple[np.ndarray, list[tuple[int, int, str]], list[tuple],
                             list[tuple[int, int, str]], np.ndarray]:
    """The ball on the pose frames (P, 3); each touch as (pose frame where the ball meets the body,
    page slot, kind), in order; each of its flights as (first pose frame, last, the flight in
    closed form); each contact as (pose frame, page slot, the part the ball sits against,
    "boot", "head" or "body"); and (P,) whether the ball of each pose frame is on its flight.

    Contacts. The ball sits against the body on the side its velocity changes towards in the
    tracking (`trackviz.ball.contact`), since a body pushes a ball and never pulls it, clear of that
    body and neither inside nor past one beside it (`trackviz.ball.against`). A pass, a shot or a
    clearance of the events is met on the frame and with the boot that swings fastest the way the
    ball leaves, within SEARCH of the event (`trackviz.ball.strike`), or on the event's own frame
    where that body has no pose, since the swing of a lent stride says nothing of when he kicked and
    its fastest boot jumps from one stride to the next; a reception on the frame within SEARCH where
    the tracking's ball comes nearest a boot, on the side it came from or, where it lies still or
    the window has no frame before, the side the tracking has it on, or on his kick's when the
    player plays it first time; the touches inside a carry (`trackviz.ball.carry_touches`) on their
    own frame. Two players' touches on one pose frame go a frame apart, and one with no free frame
    within SEARCH is not listed. On the turf the ball sits beside the boot, or on it where the boot
    is up, a volley. A header of the events sits on the head, a goalkeeper's ball in his hands and
    any other touch of a ball the tracking has clearly up on the body at the ball's height
    (`trackviz.ball.level`), on the frame the tracking's ball comes nearest it. A change of the
    tracking's ball that no event lists (`trackviz.ball.changes`) is a touch, a "deflection", of the
    body it comes nearest within REACH_M; with none that near it is left to the flight, a bounce.

    Between two contacts the ball is one flight fitted to the tracking, shifted to meet both
    (`trackviz.ball.fit`), clear of the bodies around it, but of a player whose boot touches it for
    OWN_FRAMES around his touch. It leaves a contact with the part of the spin it came with that
    goes the way it leaves, so a ball let through rolls on and does not leave faster than it came
    with nothing striking it. Two stretches are no flight and follow the tracking, shifted the same
    way: one with the ball out of play (`in_play`, a flag per pose frame), a flight ending where
    play stops and the ball easing from there onto the tracking, which lets a ball it leaves
    hanging in the air fall (`trackviz.ball.let_fall`); and one between two touches of a player
    who carries the ball in his hands, a ball that stays up beside him longer than it could fall
    (`trackviz.ball.held`), which goes with him. A goalkeeper's `gripped` stretches (`holds`) are
    neither: the ball is in his hands as they are drawn (`in_hands`) from a touch at the first
    frame to one at the last, and no other touch falls in between.

    The flights then say whether each contact is one: the ball's velocity has to change there by
    a touch's size, and away from the body. A contact that changes it into the body is set once
    more, on the side its own flights leave by. A reception, a touch inside a carry or one no
    event lists that its flights still contradict is no touch, and the ball flies on: a player
    who lets a pass run, or a change of the tracking's that was a bounce. A pass, a shot, a
    clearance, a header or a goalkeeper's ball always stays. And the ball a boot has just
    played, or is about to, is at that player's feet: where its flight would enter his own
    body, a boot that steps onto its line, the ball is moved off it the shortest way across the
    turf (`trackviz.ball.aside`), off its flight on those frames.
    """
    track = at_pose(ball, w)
    across, up = flight.changes(ball, sc.FPS)
    turns, claimed = flight.peaks(np.maximum(across, up), flight.CHANGE_MPS), set()
    boots, left, heads = bodies.boots, bodies.left, bodies.heads
    feet = np.stack([boots[:, :, :left].mean(2), boots[:, :, left:].mean(2)], 2)    # (P, N, 2, 3)
    placed, part, seat, met, kicks, hands, loose = {}, {}, {}, [], {}, set(), set()

    def frame_of(i: float) -> int:
        """The pose frame of the window at its tracking frame i, counted from its first."""
        return int(np.clip(round(float(pose.pose_frame(w.f0 + i))) - w.p0, 0, w.p - 1))

    def change(i: int, wide: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """What the tracking's ball does at a touch of the events on tracking frame i: where it
        is, its velocity before and after (`trackviz.ball.contact`) and whether it is clearly
        up (`trackviz.ball.aloft`), read on its change nearest i, of those within `wide` of it
        no touch has taken, or on the frame itself."""
        free = np.array([j for j in turns if abs(j - i) <= wide and j not in claimed], int)
        j = int(free[np.abs(free - i).argmin()]) if len(free) else i
        claimed.update([j] if len(free) else [])
        return (*flight.contact(ball, j, sc.FPS)[1:], flight.aloft(ball, j, sc.FPS))

    def way_of(v0: np.ndarray, v1: np.ndarray, or_else: np.ndarray, flat: bool) -> np.ndarray:
        """(3,) the unit way a touch pushed the ball (`trackviz.ball.push`), across the turf
        alone with `flat`; `or_else` where the tracking shows no change of a touch's size."""
        way = flight.push(v0, v1, flat)
        return or_else if way is None else way

    def beside(c: int, slot: int) -> np.ndarray:
        """The points of the bodies that stand within BESIDE_M of `slot` on pose frame c."""
        near = np.flatnonzero(np.linalg.norm(bodies.roots[c] - bodies.roots[c, slot], axis=1)
                              < BESIDE_M)
        near = near[near != slot]
        return bodies.points(np.full(len(near), c), near).reshape(-1, 3)

    def boot_of(c: int, slot: int, foot: int) -> np.ndarray:
        """The vertices of boot `foot` of `slot` on pose frame c, the left one 0."""
        return boots[c, slot, :left] if foot == 0 else boots[c, slot, left:]

    def free(c: int, slot: int) -> int | None:
        """The first pose frame from c on, within SEARCH of it, that no other player's touch
        has taken: two players on one frame go a frame apart, and a third a frame further.
        None where every one is taken, and that touch is neither placed nor listed."""
        return next((q for q in range(c, min(c + SEARCH, w.p - 1) + 1)
                     if q not in placed or placed[q][0] == slot), None)

    def place(c: int, slot: int, kind: str, where: str, own: np.ndarray, base: np.ndarray,
              toward: np.ndarray, firm: bool, on: np.ndarray | None = None) -> int:
        """A touch of `slot` on pose frame c, one `free` gave, with the ball against his
        `where`: set from `base` on the side `toward`, clear of his `own` points, neither
        inside nor past the bodies beside him and against `on`, the boot that touches it. A
        touch the events do not hold as a play is not `firm`. Returns c."""
        if c not in placed:
            seat[c] = (own, base, beside(c, slot), on)
            placed[c], part[c] = (slot, flight.against(own, base, toward, *seat[c][2:])), where
            loose.update([] if firm else [c])
        met.append((c, slot, kind))
        return c

    def on_boot(c: int, slot: int, kind: str, foot: int, toward: np.ndarray, firm: bool = False
                ) -> int | None:
        """The ball against boot `foot` of `slot` on the first free pose frame from c, on its
        side `toward` (3,); the frame, or None where none is free."""
        q = free(c, slot)
        if q is None:
            return None
        boot = boot_of(q, slot, foot)
        # on the turf beside the boot, unless the boot itself is up in the air (a volley)
        raised = float(boot[:, 2].mean())
        height = raised if raised > flight.ROLL_Z_M else BALL_RADIUS_M
        return place(q, slot, kind, "boot", bodies.points([q], [slot])[0],
                     np.r_[boot[:, :2].mean(0), height], toward, firm, boot)

    def on_body(c: int, slot: int, kind: str, height: float, toward: np.ndarray, head: bool,
                firm: bool = False) -> int | None:
        """The ball against the body of `slot` at `height`, or against his head, on the first
        free pose frame from c, on the side `toward` (3,); the frame, or None where none is."""
        q = free(c, slot)
        if q is None:
            return None
        own = bodies.points([q], [slot], 1)[0]
        return place(q, slot, kind, "head" if head else "body", own,
                     heads[q, slot].mean(0) if head else flight.level(own, height), toward, firm)

    def nearest(centre: int, slots: np.ndarray, head: bool = False) -> tuple[int, int, float]:
        """The pose frame within SEARCH of `centre` and the one of `slots` where the tracking's
        ball comes nearest a body as drawn, or its head, and how near, in metres. The ball is
        held within each body's own heights, since the tracking has a high ball over the head
        that meets it."""
        span = np.arange(max(centre - SEARCH, 0), min(centre + SEARCH, w.p - 1) + 1)
        pts = (heads[span][:, slots] if head else bodies.points(
            np.repeat(span, len(slots)), np.tile(slots, len(span))).reshape(
                len(span), len(slots), -1, 3))                               # (S, K, M, 3)
        z = np.clip(track[span, None, 2], pts[..., 2].min(-1), pts[..., 2].max(-1))
        at = np.concatenate([np.broadcast_to(track[span, None, :2], (*z.shape, 2)),
                             z[..., None]], -1)
        gap = np.linalg.norm(pts - at[:, :, None], axis=-1).min(-1)          # (S, K)
        s, k = np.unravel_index(gap.argmin(), gap.shape)
        return int(span[s]), int(slots[k]), float(gap[s, k])

    grips, held_by = {}, set()               # each held stretch's ball, and the touches at its ends
    for slot, a, b, ends in gripped:
        path = in_hands(*bodies.grip(np.arange(a, b + 1), slot))
        for c, kind in ((a, "receive"), (b, "pass" if ends == "pass" else "dribble")):
            placed[c], part[c] = (slot, path[c - a]), "body"
            met.append((c, slot, kind))
            held_by.add(c)
        grips[a, b] = path

    def in_grip(c: int, slot: int | None = None) -> bool:
        """Whether pose frame c falls in a held stretch, or within SEARCH of it, of `slot`'s."""
        return any(a - SEARCH <= c <= b + SEARCH and slot in (None, s) for s, a, b, _ in gripped)

    # a hand's touches are the stretch's own ends; a ball he drops is still to be kicked
    touched = [(slot, f, kind, how) for slot, f, kind, how in touched
               if not in_grip(frame_of(f - w.f0), slot) or (kind in TOUCH_ENDS and how != "hand")]
    for slot, f, kind, how in touched:
        if kind not in TOUCH_ENDS:
            continue
        i = f - w.f0
        point, v0, v1, up_there = change(i, WIDE)
        way, _ = flight.leaving(ball, i, sc.FPS)
        seen = bodies.measured is None or bodies.measured[frame_of(i), slot]
        c, foot, _ = flight.strike(feet[:, slot], way, frame_of(i), SEARCH if seen else 0,
                                   pose.POSE_FPS)
        raised = boot_of(c, slot, foot)[:, 2].mean()
        if how or (up_there and raised < VOLLEY * point[2]):
            c, _, _ = nearest(frame_of(i), np.array([slot]), how == "header")
            c = on_body(c, slot, kind, float(point[2]), way_of(v0, v1, np.r_[way, 0.0], False),
                        how == "header", firm=True)
            hands |= {c} if how == "hand" and c is not None else set()
        else:
            c = on_boot(c, slot, kind, foot, way_of(v0, v1, np.r_[way, 0.0], True), firm=True)
        if c is not None:
            kicks.setdefault(slot, []).append(c)
    for slot, f, kind, how in touched:
        if kind in TOUCH_ENDS:
            continue
        i = f - w.f0
        first_time = [c for c in kicks.get(slot, ()) if abs(c - frame_of(i)) <= SEARCH]
        if first_time:
            met.append((first_time[0], slot, kind))
            continue
        point, v0, v1, up_there = change(i, NARROW)
        own = flight.impulse(v0, v1)
        pushed = np.linalg.norm(own if up_there else own[:2]) >= flight.TOUCH_MPS
        if how or up_there:
            came = np.nan_to_num(v0)
            back = -came / np.linalg.norm(came) if came.any() else np.array([0.0, 0.0, 1.0])
            c, _, _ = nearest(frame_of(i), np.array([slot]), how == "header")
            foot = None
        else:
            span = np.arange(max(frame_of(i) - SEARCH, 0), min(frame_of(i) + SEARCH, w.p - 1) + 1)
            gap = np.linalg.norm(boots[span, slot] - track[span, None], axis=-1)
            c = int(span[gap.min(1).argmin()])
            foot = int(gap[c - span[0]].argmin() >= left)
            came = track[c, :2] - track[max(c - 3, 0), :2]
            if np.linalg.norm(came) < 1e-3:
                # no frame before it, or a ball at rest: the side the tracking has the ball on
                came = boot_of(c, slot, foot)[:, :2].mean(0) - track[c, :2]
            size = np.linalg.norm(came)
            back = np.r_[-came / size, 0.0] if size > 1e-9 else np.array([1.0, 0.0, 0.0])
        # a ball out of his reach that only goes on slowing as a free one does is not his yet
        if not how and not pushed and (np.linalg.norm(track[c, :2] - bodies.roots[c, slot])
                                       > REACH_M[up_there]):
            continue
        if foot is None:
            c = on_body(c, slot, kind, float(point[2]), way_of(v0, v1, back, False),
                        how == "header", firm=bool(how))
            hands |= {c} if how == "hand" and c is not None else set()
        else:
            on_boot(c, slot, kind, foot, way_of(v0, v1, back, True))
    # a carrier's touches are small and close together, under what the tracking's ball tells
    # apart: it only has to speed up beside the swing of his boot, on the turf and within his
    # reach, and the ball goes the way he runs; the flights then say which of them are touches
    speed = np.r_[0.0, np.linalg.norm(np.diff(ball[:, :2], axis=0), axis=1)]
    rises = at_pose(np.r_[0.0, np.diff(speed)], w) > 0
    for slot, first, last in carried:
        taken = [c for c, s, _ in met if s == slot]
        for c in flight.carry_touches(boots[:, slot], tracked[:, slot], rises, first, last, taken):
            if (track[c, 2] >= flight.AIRBORNE_M or in_grip(c, slot)
                    or np.linalg.norm(track[c, :2] - bodies.roots[c, slot]) > REACH_M[0]):
                continue
            run = tracked[min(c + 1, w.p - 1), slot] - tracked[max(c - 1, 0), slot]
            foot = int(np.linalg.norm(boots[c, slot] - track[c], axis=-1).argmin() >= left)
            on_boot(c, slot, "dribble", foot, np.r_[run / max(np.linalg.norm(run), 1e-9), 0.0])
    for j in turns:
        t, point, v0, v1 = flight.contact(ball, int(j), sc.FPS)
        c, aloft = frame_of(t), flight.aloft(ball, int(j), sc.FPS)
        # a change that only turns the fall upwards at the turf is a bounce, the flight's own
        if (j in claimed or not in_play[c:c + SEARCH + 1].any() or in_grip(c)
                or (across[j] < flight.CHANGE_MPS and not aloft)):
            continue
        near = np.flatnonzero(np.linalg.norm(bodies.roots[c] - point[:2], axis=1)
                              <= REACH_M[aloft])
        if not len(near):
            continue
        c, slot, _ = nearest(c, near)
        if any(abs(c - q) <= SEARCH for q in placed):
            continue
        if aloft:
            on_body(c, slot, "deflection", float(point[2]), way_of(v0, v1, v1, False), False)
        else:
            foot = int(np.linalg.norm(boots[c, slot] - track[c], axis=-1).argmin() >= left)
            on_boot(c, slot, "deflection", foot, way_of(v0, v1, v1, True))

    stops = np.flatnonzero(~in_play & np.r_[True, in_play[:-1]])
    fits = {}

    def lay() -> tuple[np.ndarray, list[tuple], int]:
        """The ball on every pose frame from the contacts as placed, its flights and how many
        stretches it spends in a player's hands. A stretch with no touch at all (a stoppage)
        places nothing and follows the tracking; a flight fitted once is kept while what it was
        fitted to stays."""
        at = np.array(sorted({0, w.p - 1} | set(placed)))
        shift = np.array([placed[c][1] - track[c] if c in placed else np.zeros(3) for c in at])
        shifted = track + np.column_stack([np.interp(np.arange(w.p), at, shift[:, d])
                                           for d in range(3)])
        shifted[:, 2] = np.maximum(shifted[:, 2], BALL_RADIUS_M)
        alone = np.linalg.norm(bodies.roots - shifted[:, None, :2], axis=-1).min(1) > ALONE_M
        shifted[:, 2] = flight.let_fall(shifted[:, 2], alone & ~in_play, pose.POSE_FPS)
        k, n = np.nonzero(np.linalg.norm(bodies.roots - shifted[:, None, :2], axis=-1) < NEAR_M)
        solid = bodies.points(k, n)
        # a hand or a boot slips between every BODY_STEP-th vertex: the bodies beside the ball
        # are read whole, what of them lies within CLOSE_M of it
        beside_ball = np.flatnonzero(np.linalg.norm(bodies.roots[k, n] - shifted[k, :2], axis=1)
                                     < BESIDE_M)
        close = {i: body[np.linalg.norm(body - shifted[k[i]], axis=1) < CLOSE_M]
                 for rows in np.array_split(beside_ball, len(beside_ball) // avatar.CHUNK + 1)
                 for i, body in zip(rows, bodies.points(k[rows], n[rows], 1))}

        def around(q: int, own: tuple) -> np.ndarray:
            """The points of the bodies round the ball on pose frame q, but of the players
            whose boot touches it within OWN_FRAMES."""
            rows = np.flatnonzero((k == q) & ~np.isin(n, [s for c, s in own
                                                          if abs(q - c) <= OWN_FRAMES]))
            return np.concatenate([solid[rows].reshape(-1, 3),
                                   *(close[i] for i in rows if i in close)])

        def flown(a: int, own: tuple, path: np.ndarray) -> list[np.ndarray]:
            """Per pose frame from a, what lies within CLOSE_M of the ball on `path` (F, 3) of
            the bodies that stand beside it there, read whole, but of the players of `own`
            around their touch: a flight runs off the tracking it was fitted to, past bodies
            the tracked ball never came beside."""
            q, s = np.nonzero(np.linalg.norm(bodies.roots[a:a + len(path)] - path[:, None, :2],
                                             axis=-1) < BESIDE_M)
            theirs = [(i, j) for i, j in zip(q, s)
                      if not any(j == slot and abs(a + i - c) <= OWN_FRAMES for c, slot in own)]
            out = [np.zeros((0, 3))] * len(path)
            for (i, _), body in zip(theirs, bodies.points([a + i for i, _ in theirs],
                                                          [j for _, j in theirs], 1)):
                out[i] = np.r_[out[i], body[np.linalg.norm(body - path[i], axis=1) < CLOSE_M]]
            return out

        pivots = sorted(set(at.tolist()) | set(stops[(stops > 0) & (stops < w.p - 1)].tolist()))
        drawn, flights, held, rims = shifted.copy(), [], 0, {}
        for a, b in zip(pivots[:-1], pivots[1:]):
            over = [(g, path) for g, path in grips.items() if g[0] <= a and b <= g[1]]
            if over:
                (first, _), path = over[0]
                drawn[a:b + 1] = path[a - first:b - first + 1]
                held += (a == first)
                continue
            if b - a < 2 or not in_play[a + 1:b].all():
                if a and not in_play[a + 1:b].any():
                    # play stops where the flight had it, and the ball eases onto the tracking
                    n_ease = min(round(STOP_S * pose.POSE_FPS), b - a)
                    u = np.arange(1, n_ease + 1) / (n_ease + 1)
                    drawn[a + 1:a + 1 + n_ease] += ((1 - u * u * (3 - 2 * u))[:, None]
                                                    * (drawn[a] - shifted[a]))
                    drawn[a:b, 2] = np.maximum(drawn[a:b, 2], BALL_RADIUS_M)
                continue
            slots = [placed[c][0] for c in (a, b) if c in placed]
            if len(slots) == 2 and slots[0] == slots[1] and (
                    {a, b} <= hands or flight.held(track[a + 1:b, 2], pose.POSE_FPS)):
                # in his hands: with him, from where it met him to where it leaves him
                u = ((np.arange(a, b + 1) - a) / (b - a))[:, None]
                rel = [placed[c][1] - np.r_[tracked[c, slots[0]], 0.0] for c in (a, b)]
                drawn[a:b + 1] = (np.c_[tracked[a:b + 1, slots[0]], np.zeros(b - a + 1)]
                                  + (1 - u) * rel[0] + u * rel[1])
                held += 1
                continue
            own = tuple((c, placed[c][0]) for c in (a, b)
                        if c in placed and (part[c] == "boot" or c in held_by))
            # what the flight before brought the ball's rim there at, for the next one to keep
            spin = rims.get(a) if a in placed else None
            key = (a, b, b in placed, own, shifted[a:b + 1].tobytes(),
                   None if spin is None else spin.tobytes())
            t = np.arange(b - a + 1) / pose.POSE_FPS
            round_it = [around(q, own) for q in range(a, b + 1)] if key not in fits else []
            for _ in range(0 if key in fits else REFITS + 1):
                fits[key] = flight.fit(t, shifted[a:b + 1], arrive=b in placed, bodies=round_it,
                                       spin=spin)
                path = fits[key].at(t)
                near = flown(a, own, path)
                if all(not len(body) or np.linalg.norm(body - centre, axis=1).min()
                       >= BALL_RADIUS_M + flight.CLEAR_M / 2 for body, centre in zip(near, path)):
                    break
                round_it = [np.r_[seen, body] for seen, body in zip(round_it, near)]
            rims[b] = fits[key].spin
            drawn[a:b + 1] = fits[key].at(t)
            flights.append((int(a), int(b), fits[key]))
        return drawn, flights, held

    # each contact against its own flights: set once more, or taken out
    turned = set()
    for _ in range(2 * len(placed) + 1):
        drawn, flights, held = lay()
        comes, goes = {b: f for _, b, f in flights}, {a: f for a, _, f in flights}
        turn, drop = {}, []
        for c, (slot, centre) in placed.items():
            if c not in comes or c not in goes or c in held_by:
                continue
            dv = goes[c].v_out[0] - comes[c].v_in[-1]
            points = boots[c, slot] if part[c] == "boot" else seat[c][0]
            out = centre - points[np.linalg.norm(points - centre, axis=1).argmin()]
            flat = dv * ([1.0, 1.0, 0.0] if part[c] == "boot" else 1.0)
            if np.linalg.norm(dv) < flight.TOUCH_MPS and c in loose:
                drop.append(c)
            elif dv @ out < 0 and c not in turned and np.linalg.norm(flat) > 1e-6:
                turn[c] = flat / np.linalg.norm(flat)
            elif dv @ out < 0 and c in loose:
                drop.append(c)
        if not turn and not drop:
            break
        for c, way in turn.items():
            turned.add(c)
            own, base, others, on = seat[c]
            placed[c] = (placed[c][0], flight.against(own, base, way, others, on))
        for c in drop:
            del placed[c], part[c]
            met[:] = [m for m in met if m[0] != c]
    else:
        drawn, flights, held = lay()
    # round the feet of the player whose boot has just played the ball, or is about to
    on_flight, rolled = np.ones(w.p, bool), drawn.copy()
    for a, b, _ in flights:
        span, aside = np.arange(a + OWN_FRAMES + 1, b - OWN_FRAMES), np.zeros((b + 1, 3))
        for slot in {placed[c][0] for c in (a, b) if c in placed and part[c] == "boot"}:
            near = span[np.linalg.norm(bodies.roots[span, slot] - rolled[span, :2], axis=1)
                        < BESIDE_M]
            for q, own in zip(near, bodies.points(near, np.full(len(near), slot), 1)):
                aside[q, :2] += flight.aside(own, rolled[q] + aside[q])
        moved = np.abs(aside).sum(1) > 0
        for q in np.flatnonzero(moved):
            for step in range(-EASE, EASE + 1):
                eased = aside[q] * (1 - abs(step) / (EASE + 1))
                if (a < q + step < b and (step == 0 or not moved[q + step]) and np.linalg.norm(
                        eased) > np.linalg.norm(drawn[q + step] - rolled[q + step])):
                    drawn[q + step], on_flight[q + step] = rolled[q + step] + eased, False
    kinds, parts = [kind for _, _, kind in met], list(part.values())
    gaps = np.array([np.linalg.norm(placed[c][1] - track[c]) for c in placed])
    gap = (f"the ball moved there a median {np.median(gaps):.2f} and at most {gaps.max():.2f} m"
           if len(gaps) else "nothing moved")
    off = np.linalg.norm(drawn[:, :2] - track[:, :2], axis=1)
    high = np.abs(drawn[:, 2] - track[:, 2])
    print(f"touches: {len(touched)} in the events, {kinds.count('dribble')} in carries, "
          f"{kinds.count('deflection')} no event lists; {len(placed)} contacts against a body, "
          f"{parts.count('boot')} on a boot, {parts.count('head')} on a head and "
          f"{parts.count('body')} on the body at the ball's height, {gap}; {len(flights)} flights "
          f"with {sum(len(f.bounces) for _, _, f in flights)} bounces and {held} stretches in a "
          f"player's hands; the ball drawn off the tracking across the turf by a median "
          f"{np.median(off):.2f} and at most {off.max():.2f} m, in height by a median "
          f"{np.median(high) * 100:.0f} cm and at most {high.max() * 100:.0f}")
    return (drawn, sorted(met), flights, sorted((c, s, part[c]) for c, (s, _) in placed.items()),
            on_flight)


def flights_data(flights: list[tuple], keep: np.ndarray, start: int = 0) -> list[dict]:
    """A window's flights as the page reads them (page.html, `ballAt`): for each unbroken run of
    two or more pose frames of a flight that `keep` (P,) flags, the run's first and last pose
    frame and the flight's own first, all counted from `start`, and the flight's nodes, metres to
    a hundredth of a millimetre. Where `keep` is off the ball as drawn has left its flight, a
    scored ball's rest or a join between two windows, and the page reads its samples there."""
    rows = []
    for a, b, f in flights:
        on = a + np.flatnonzero(keep[a:b + 1])
        nodes = {"t": np.round(f.t, 7).tolist(),
                 **{k: np.round(getattr(f, k), 5).tolist() for k in ("p", "v_in", "v_out")}}
        rows += [{"from": int(run[0]) - start, "to": int(run[-1]) - start, "at": a - start, **nodes}
                 for run in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(run) > 1]
    return rows


def free_kicks(pp: pd.DataFrame, order: list, team: np.ndarray, in_play: np.ndarray,
               drawn: np.ndarray, tracked: np.ndarray, w: Window) -> list[tuple]:
    """A touch at each free kick of the window, which the events do not hold: on the pose frame play
    resumes before the possession the kick starts (its phase starts at the kick), by the player of
    the kicking team nearest the ball there. Law 11 judges a free kick, unlike a throw-in, a goal
    kick or a corner kick (11.3)."""
    resumes = np.flatnonzero(in_play & ~np.r_[True, in_play[:-1]])
    rows = []
    for r in pp[pp.start_type.isin(FREE_KICKS)].itertuples():
        c = round(float(pose.pose_frame(r.frame_start))) - w.p0
        kick = resumes[resumes <= c]
        if not len(kick) or r.player_id not in order:
            continue
        k, mine = int(kick[-1]), team[order.index(r.player_id)]
        kicking = mine if r.start_type == "free_kick_reception" else team[team != mine][0]
        slots = np.flatnonzero(team == kicking)
        s = slots[np.argmin(np.hypot(*(tracked[k, slots] - drawn[k, :2]).T))]
        rows.append((k, int(kicking), "touch", order[s]))
    return rows


def offside_layer(fr: pd.DataFrame, order: list, match: sc.Match, ph: pd.DataFrame,
                  drawn: np.ndarray, tracked: np.ndarray, extent: np.ndarray, points: np.ndarray,
                  measured: np.ndarray, met: list[tuple[int, int, str]], w: Window,
                  pp: pd.DataFrame) -> dict:
    """Per pose frame, Law 11's reading for the team on the ball, off the ball and the bodies as
    drawn: live, read on the frame itself, except from a pass or a shot (a free kick is one or the
    other) to the next touch of anyone, when it holds as that play found it, "At the pass" or "At
    the shot", the moment Law 11 judges (HOLDS): the line that decides and
    what sets it (the second-last defender, the ball or halfway), the point that sets it (the
    defender's body or the ball's leading part), each attacker in an offside position with the
    point of his body beyond the line, which of those bodies are estimated, which play holds a
    frame after its own, and `played`, the page slot of who has the ball or played it last, who
    is not judged and whose team is the one attacking, -1 where no line is read: with the
    bodies' extents it is what reading the line again with a player moved takes.

    The team on the ball is the team of the moment the frame follows (`trackviz.offside.moments`),
    the touches as drawn (`met`), each for its player's team: a touch of the events or a dribble
    starts one; a touch no event lists, a "deflection", is not a play, a new moment by a
    team-mate of the team judged and a deflection that keeps the moment by an opponent (Law 11.2);
    a free kick is a touch at the kick (`free_kicks`); and the ball out of play, where no phase
    runs, ends it, so a throw-in, a goal kick or a corner kick draws no line until the first touch
    after it (11.3)."""
    roster = match.roster.set_index("player_id")
    team = np.array([int(roster.team_id[p]) for p in order])
    # a first-time pass receives and plays on one frame: the play is the moment, so it goes last
    rows = [(c, team[s], "deflection" if k == "deflection" else "touch", order[s], k)
            for c, s, k in sorted(met, key=lambda m: (m[0], m[2] in TOUCH_ENDS))]
    in_play = playing(ph, w)
    stops = np.flatnonzero(~in_play & np.r_[True, in_play[:-1]])
    rows += [(c, -1, "stop", -1, "stop") for c in stops]
    rows += [(*r, "free_kick") for r in free_kicks(pp, order, team, in_play, drawn, tracked, w)]
    touches_ = (pd.DataFrame(rows, columns=["frame", "team_id", "kind", "player_id", "play"])
                .sort_values("frame", kind="stable", ignore_index=True))

    at = offside.moments(touches_, w.p)
    read, held_by = np.arange(w.p), np.full(w.p, None, object)
    frame_of = touches_.frame.to_numpy(int)
    for i in np.flatnonzero(touches_.play.isin(HOLDS).to_numpy()):
        later = frame_of[(np.arange(len(frame_of)) > i) & (frame_of > frame_of[i])]
        end = int(later.min()) if len(later) else w.p
        read[frame_of[i]:end] = frame_of[i]
        held_by[frame_of[i] + 1:end] = "shot" if touches_.play[i] == "shot" else "pass"
    judged_ = np.flatnonzero(at >= 0)
    keys = pd.DataFrame({"frame_id": read[judged_], "ball_x": drawn[read[judged_], 0],
                         "ball_poss_team_id": pd.array(touches_.team_id.to_numpy()[at[judged_]],
                                                       dtype="Int64"),
                         "ball_poss_player_id": pd.array(touches_.player_id.to_numpy()[at[judged_]],
                                                         dtype="Int64")}).drop_duplicates("frame_id")

    k, n = np.meshgrid(np.arange(w.p), np.arange(len(order)), indexing="ij")
    players = pd.DataFrame({"frame_id": k.ravel(), "player_id": np.array(order)[n.ravel()],
                            "slot": n.ravel(), "team": roster.team[np.array(order)[n.ravel()]]
                            .to_numpy(), "period": int(fr.period.iloc[0]),
                            "x": tracked[k, n, 0].ravel(), "x_min": extent[k, n, 0].ravel(),
                            "x_max": extent[k, n, 1].ravel()})
    off = offside.positions(keys, players, match)
    fronts = np.full((w.p, len(order)), np.nan)
    none = {"line": None, "by": None, "attack": 0, "setter": -1, "point": None,
            "estimated": False, "attackers": [], "held": None, "played": -1}
    slot_of = {p: i for i, p in enumerate(order)}
    reading = {}
    for c, g in off.groupby("frame_id"):
        s = int(g.slot[g.sets_line].iloc[0]) if g.sets_line.any() else -1
        end = int(g.attack_sign.iloc[0] > 0)             # the body's end towards the attack
        by, line = g.line_by.iloc[0], float(g.line_x.iloc[0])
        # the point that sets the line: the defender's body, or the ball's leading part
        point = (points[c, s, end] if by == "defender" else
                 [line, *drawn[c, 1:]] if by == "ball" else None)
        reading[c] = {
            "line": None if by is None else round(line, 3), "by": by,
            "attack": int(g.attack_sign.iloc[0]), "setter": s if by == "defender" else -1,
            "point": None if point is None else np.round(point, 3).tolist(),
            "estimated": bool(by == "defender" and not measured[c, s]),
            "attackers": [[a, *np.round(points[c, a, end], 3).tolist(), int(not measured[c, a])]
                          for a in g.slot[g.offside].astype(int)]}
        fronts[c, g.slot.to_numpy(int)] = g.front_x.to_numpy()
    per = [none] * w.p
    for f in judged_:
        if read[f] in reading:
            per[f] = {**reading[read[f]], "held": held_by[f],
                      "played": slot_of[touches_.player_id[at[f]]]}
    out = {key: [p[key] for p in per] for key in none}
    out["front"] = b64(np.rint(np.nan_to_num(fronts, nan=MISSING / 100) * 100).astype(np.int16))
    out["plays"] = [[c_, slot] for c_, slot, kind in met if kind in TOUCH_ENDS]
    lines = sum(v is not None for v in out["line"])
    by = pd.Series(out["by"]).value_counts().to_dict()
    held = pd.Series(out["held"]).value_counts().to_dict()
    lit = np.array([bool(a) for a in out["attackers"]])
    live = (np.array([h is None for h in out["held"]])
            & np.array([v is not None for v in out["line"]]))
    print(f"offside: a line on {lines} of {w.p} pose frames ({by}), live on {live.sum()}, held on "
          f"{held} ({len(touches_[touches_.kind == 'stop'])} stops, "
          f"{int((touches_.play == 'free_kick').sum())} free kicks); an offside position on "
          f"{lit.sum()}, {(lit & live).sum()} of them live; a line set by an estimated body on "
          f"{sum(out['estimated'])}")
    return out


# What the page's event cards show of each dynamic event, SkillCorner's own columns
# (docs/data_specs/fields.md), worded for a coach in the page.
FACTS = {
    "player_possession": (
        "start_type", "end_type", "pass_outcome", "one_touch", "quick_pass", "carry", "is_header",
        "high_pass", "pass_range", "pass_distance", "overall_pressure_start",
        "overall_pressure_end", "time_to_impact_start", "space_constraint_start",
        "passing_option_ease_start", "reception_difficulty_start", "n_passing_options",
        "n_off_ball_runs", "n_passing_options_line_break", "furthest_line_break",
        "furthest_line_break_type", "n_opponents_bypassed", "possession_epv_total",
        "pass_epv_total", "possession_epv_delta_for", "distance_covered", "speed_avg",
        "team_in_possession_phase_type", "lead_to_shot", "lead_to_goal"),
    "passing_option": (
        "passing_option_score", "dangerous", "difficult_pass_target", "targeted", "received",
        "received_in_space", "pass_ahead", "first_line_break", "first_line_break_type",
        "second_last_line_break", "second_last_line_break_type", "last_line_break",
        "last_line_break_type", "n_opponents_bypassed", "interplayer_distance",
        "organised_defense", "inside_defensive_shape_end", "n_simultaneous_passing_options",
        "associated_off_ball_run_subtype", "lead_to_shot", "lead_to_goal"),
    "off_ball_run": (
        "passing_option_score", "dangerous", "difficult_pass_target", "targeted", "received",
        "received_in_space", "speed_avg", "speed_avg_band", "distance_covered",
        "intended_run_behind", "push_defensive_line", "break_defensive_line", "give_and_go",
        "n_simultaneous_runs", "in_to_out", "out_to_in", "n_opponents_overtaken",
        "lead_to_shot", "lead_to_goal"),
    "on_ball_engagement": (
        "pressing_chain", "pressing_chain_length", "index_in_pressing_chain",
        "pressing_chain_end_type", "reduce_possession_danger", "stop_possession_danger",
        "force_backward", "beaten_by_possession", "beaten_by_movement", "goal_side_start",
        "goal_side_end", "speed_avg", "speed_avg_band", "consecutive_on_ball_engagements",
        "affected_line_break", "possession_danger", "lead_to_shot", "lead_to_goal"),
}


def event_rows(events: pd.DataFrame, index: dict, w: Window) -> list[dict]:
    """The window's possessions, options, runs and engagements, their players as page slots, and
    each one's FACTS where the provider fills them."""
    def slot(v: float) -> int | None:
        return index.get(int(v)) if pd.notna(v) else None

    def plain(v: object) -> object:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        return round(float(v), 3) if isinstance(v, (int, float, np.number)) else str(v)

    rows = events[events.event_type.isin(FACTS)]
    return [{"id": str(r["event_id"]), "type": r["event_type"],
             "subtype": None if pd.isna(r["event_subtype"]) else r["event_subtype"],
             "player": slot(r["player_id"]), "carrier": slot(r["player_in_possession_id"]),
             "target": slot(r["player_targeted_id"]), "start": int(r["frame_start"]) - w.f0,
             "end": int(r["frame_end"]) - w.f0,
             "xthreat": None if pd.isna(r["xthreat"]) else round(float(r["xthreat"]), 4),
             "xpass": None if pd.isna(r["xpass_completion"])
             else round(float(r["xpass_completion"]), 3),
             "end_type": None if pd.isna(r["end_type"]) else r["end_type"],
             "outcome": None if pd.isna(r["pass_outcome"]) else r["pass_outcome"],
             "facts": {c: plain(r[c]) for c in FACTS[r["event_type"]] if pd.notna(r[c])}}
            for _, r in rows.iterrows()]


def xthreat_top() -> float:
    """The 99th percentile of xThreat over every passing option of every match: the lane width
    the page reaches its widest at."""
    ids = sc.match_ids()
    # in series: a worker a match would import this module, torch and MHR with it, to read two
    # columns of that match's events
    x = np.concatenate([_option_xthreat(m) for m in ids])
    top = float(np.quantile(x, 0.99))
    print(f"xThreat: 99th percentile {top:.4f} over {len(x)} passing options of {len(ids)} matches")
    return top


def _option_xthreat(match_id: int) -> np.ndarray:
    ev = sc.read_events(match_id, columns=["event_type", "xthreat"])
    return ev.loc[ev.event_type == "passing_option", "xthreat"].dropna().to_numpy()


def png(image: np.ndarray | PIL.Image.Image) -> str:
    """An image as a PNG in base64, as the page sets an image's source."""
    buf = io.BytesIO()
    (image if isinstance(image, PIL.Image.Image) else PIL.Image.fromarray(image)).save(
        buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def mark() -> str:
    """trackviz's horizontal logo for a dark header, the package's own copy, cropped to what it
    draws, its glow included, 128 px tall."""
    img = PIL.Image.open(LOGO).convert("RGBA")
    drawn = PIL.Image.fromarray((np.asarray(img)[..., 3] > 2).astype(np.uint8) * 255).getbbox()
    out = img.crop(drawn)
    return png(out.resize((round(out.width * 128 / out.height), 128), PIL.Image.LANCZOS))


def avatar_data(av: avatar.Avatar) -> dict:
    """The avatar the page skins: its mesh at rest on the pitch, with the vertex each of its
    vertices comes from; the kit's regions and the number boxes; what a goalkeeper's gloves add to
    each vertex, its offset as an int8 per coordinate in steps of `kit.GLOVE_STEP_M` and the gloved
    normal as an int8 per coordinate over 127, none on the boots (`kit.gloves`); the rig as the page
    composes it (`Avatar.skeleton`) and each joint's rest pose, the bind; the pose correctives'
    basis, float16 and gzipped, which the page sums on the GPU; and where the eyes sit and look in
    the head's own frame, MHR's eye joints at rest."""
    m = av.mesh()
    head = torch.linalg.inv(av.rest[av.names.index("c_head")])
    eyes = av.rest[[av.names.index(e) for e in ("l_eye", "r_eye")], :3, 3].mean(0)
    wide = np.uint16 if len(m["position"]) < 65536 else np.uint32
    basis = av.basis.cpu().numpy().astype(np.float16)
    offset, normal = kit.gloves(av)
    body = len(m["position"]) - len(av.boots[0])
    glove = np.zeros((len(m["position"]), 2, 3), np.int8)
    glove[:body, 0] = np.rint(offset[m["source"][:body]] / kit.GLOVE_STEP_M)
    glove[:body, 1] = np.rint(normal[m["source"][:body]] * 127)
    return {"rig": av.skeleton(), "rest": b64(av.rest.cpu().numpy().astype(np.float32)),
            "position": b64(m["position"]), "normal": b64(m["normal"]), "uv": b64(m["uv"]),
            "index": b64(m["index"]), "weight": b64(m["weight"]),
            "faces": b64(m["faces"].astype(wide)), "source": b64(m["source"].astype(wide)),
            "count": len(m["position"]),
            "glove_offset": b64(glove[:, 0]), "glove_normal": b64(glove[:, 1]),
            "glove_step": kit.GLOVE_STEP_M, "glove_regions": list(kit.GLOVES),
            "basis": base64.b64encode(gzip.compress(basis.tobytes(), 9, mtime=0)).decode(),
            "components": len(basis), "vertices": len(av.vertices),
            "regions": png(kit.regions(av)), "region_names": list(kit.REGIONS),
            "numbers": kit.numbers(av), "surface": [kit.SURFACE[r] for r in kit.REGIONS],
            "number_surface": kit.NUMBER_SURFACE,
            "eyes": (head[:3, :3] @ eyes + head[:3, 3]).cpu().numpy().round(5).tolist(),
            "gaze": (head[:3, :3] @ torch.tensor([0.0, -1.0, 0.0], device=av.device))
            .cpu().numpy().round(5).tolist()}


def window_data(w: Window, match: sc.Match, av: avatar.Avatar, ev: pd.DataFrame,
                ph: pd.DataFrame, joints: pd.DataFrame, frames: pd.DataFrame | None = None,
                players: pd.DataFrame | None = None, library: strides.Library | None = None
                ) -> dict:
    """One window as the page draws it, measured and printed as it goes: the frames and the
    players in page order, the tracking (T, N, 2) and its speeds (P, N), the motion of every
    player on every pose frame with its rotations packed in five bytes a slot, its pose
    correctives as int8 codes (P, N, K) and their scale, and which are measured (P, N), the
    avatar that skins them (on `av`'s correctives basis if it has one, else the window's own),
    each body's extent along x that Law 11 counts (P, N, 2), the ball as drawn (P, 3), its
    flights, its touches (pose frame, page slot, kind), its contacts (pose frame, page slot, the
    part it sits on) and whether each pose frame's ball is on its flight (`ball_as_drawn`), the
    kicks among the touches (page slot, pose frame, tracking frame, from the window's first), the
    window's events and goals, and the offside layer. `joints` may hold pose rows of other
    windows; the match's own `frames` and `players` spare a cache read; and `library` lends a
    stride to the bodies with no pose (`lend`), which stand in a stance without it."""
    fr, pl, order, xy, ball = tracking(match, w, frames, players)
    index = {p: i for i, p in enumerate(order)}
    tracked = at_pose(xy, w)
    rows = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                  & joints.pose_frame_id.between(w.p0, w.p0 + w.p - 1)]
    assert not rows.duplicated(["pose_frame_id", "player_id"]).any()
    k, n, body, err, lent = lend(library, *bodies(rows, index, tracked, w), tracked, ball, w,
                                 order)
    # kinematics leaves a run's lone frame and a broken step without velocity; standing still
    # there keeps one NaN from spreading through facing's unwrap to every later frame
    velocity = np.nan_to_num(at_pose(np.stack([
        pl.pivot(index="frame_id", columns="player_id", values=c)[order].to_numpy()
        for c in ("vx", "vy")], -1), w))
    events = ev[(ev.frame_end >= w.f0) & (ev.frame_start <= w.f1)].sort_values(["frame_start",
                                                                                "event_id"])
    pp = events[events.event_type == "player_possession"]
    touched = touches(pp, index, w)
    basis = None if av.basis is None else av.basis.cpu().numpy().astype(np.float16)
    av, motion, packed, codes, scale = avatars(av, k, n, body, err, tracked, facing(xy, ball, w),
                                               velocity, basis, kicks_of(touched, w), lent)
    marks = timeline.timeline(match, ph, ev)       # the scorer's team from the running score
    goals = marks[(marks.kind == "goal") & marks.frame_start.between(w.f0, w.f1)]
    return {"frames": fr, "order": order, "xy": xy, "speed": np.linalg.norm(velocity, axis=-1),
            "motion": motion, "packed": packed, "avatar": av,
            "correctives": codes.reshape(w.p, len(order), -1), "corrective_scale": scale,
            "events": event_rows(events, index, w),
            "goals": [{"frame": int(g.frame_start) - w.f0,
                       "side": "home" if g.team_id == match.team_ids["home"] else "away",
                       "label": g.label} for g in goals.itertuples(index=False)],
            **ball_on_bodies(av, motion, w, match, pp, ph, frames, (fr, order, xy, ball))}


def ball_on_bodies(av: avatar.Avatar, motion: avatar.Motion, w: Window, match: sc.Match,
                   pp: pd.DataFrame, ph: pd.DataFrame, frames: pd.DataFrame | None,
                   track: tuple) -> dict:
    """What a window reads off its bodies once they are built, of `window_data`'s: which are
    measured, their extents, the ball with its flights, touches, contacts and kicks, and the
    offside layer. `pp` are the window's player possessions, `track` what `tracking` gives of it
    without its player rows, and `frames` the match's, past the window's ends."""
    fr, order, xy, ball = track
    index, tracked = {p: i for i, p in enumerate(order)}, at_pose(xy, w)
    touched = touches(pp, index, w)
    extent, points, boots, heads = bodies_as_drawn(av, motion, len(order))
    measured = motion.measured.reshape(w.p, len(order))
    drawn, met, flights, contacts, on_flight = ball_as_drawn(
        ball, tracked, touched, carries(pp, index, w), w, playing(ph, w),
        drawn_bodies(av, motion, len(order), boots, heads),
        holds(pp, index, w, match, fr if frames is None else frames))
    off = offside_layer(fr, order, match, ph, drawn, tracked, extent, points, measured, met, w,
                        pp)
    kicked = [(slot, c, f - w.f0) for (slot, c), (_, f, _, _) in
              zip(kicks_of(touched, w), [t for t in touched if t[2] in TOUCH_ENDS])]
    return {"measured": measured, "extent": extent, "ball": drawn, "flights": flights,
            "touches": met, "kicks": kicked, "contacts": contacts, "on_flight": on_flight,
            "offside": off}


def match_data(match: sc.Match, av: avatar.Avatar) -> dict:
    """What the page reads once per match: its names, its competition and pitch, the kits, the
    avatar, the vision model's constants, the xThreat the lanes reach their widest at, and the
    mark."""
    sheet = match.sheet
    kits = {side: kitcolours.Kit.from_sheet(sheet[f"{side}_team_kit"])
            for side in ("home", "away")}
    keepers = kitcolours.keepers(kits["home"], kits["away"], style.avoid(PALETTE))
    return {
        "match": {"id": match.match_id, "home": sheet["home_team"]["short_name"],
                  "away": sheet["away_team"]["short_name"], "date": sheet["date_time"][:10],
                  "competition": chips(match)[0],
                  "pitch": [match.pitch_length, match.pitch_width], "fps": int(sc.FPS),
                  "pose_fps": int(pose.POSE_FPS)},
        "kits": {**{s: asdict(k) for s, k in kits.items()},
                 "keepers": {s: asdict(k) for s, k in keepers.items()}},
        "avatar": avatar_data(av),
        "xthreat_top": round(xthreat_top(), 4),
        "vision": {"half_angle": float(np.deg2rad(vision.VISION_ANGLE_DEG) / 2),
                   "sigma_r": vision.SIGMA_R_M, "sigma_a": vision.SIGMA_A_RAD,
                   "radial": [vision.RADIAL_SPEED_GAIN, vision.RADIAL_SPEED_BASE,
                              vision.RADIAL_SPEED_CAP],
                   "angular": [vision.ANGULAR_SPEED_GAIN, vision.ANGULAR_SPEED_BASE,
                               vision.ANGULAR_SPEED_CAP],
                   "width": vision.HUMAN_WIDTH_M, "depth": vision.HUMAN_DEPTH_M,
                   "alpha": vision.MAX_OCCLUSION_ALPHA, "sigma_occ": vision.OCCLUSION_SIGMA_RAD,
                   "up": float(np.deg2rad(vision.VERTICAL_UP_DEG)),
                   "down": float(np.deg2rad(vision.VERTICAL_DOWN_DEG))},
        "mark": mark(),
    }


def player_rows(match: sc.Match, ids: list) -> list[dict]:
    """The page's row for each player of `ids`, in that order."""
    roster = match.roster.set_index("player_id")
    return [{"id": int(p), "side": roster.team[p], "number": int(roster.jersey_number[p]),
             "name": roster.short_name[p], "position": roster.position[p]} for p in ids]


def build(w: Window, device: str | None = None) -> dict:
    """Everything the page reads for one window, measured and printed as it goes, as one JSON
    the viewer's checks read (`as_json`). The bodies are fitted on `device`, "cuda" or "cpu", the
    GPU if there is one when none is given."""
    t0 = time.perf_counter()
    match = sc.read_match(w.match_id)
    av = kit.dress(avatar.Avatar.build(device))
    ev, ph = sc.read_events(w.match_id), sc.read_phases(w.match_id)
    win = window_data(w, match, av, ev, ph, pose.load_joints(w.match_id),
                      library=strides.Library.load())
    data = as_json(w, match, win, match_data(match, win["avatar"]))
    print(f"T={len(win['frames'])} N={len(win['order'])} P={w.p} events={len(data['events'])} "
          f"goals={len(data['goals'])}; {time.perf_counter() - t0:.1f} s")
    return data


def as_json(w: Window, match: sc.Match, win: dict, once: dict) -> dict:
    """A window built by `window_data` and its match's `match_data` as the one JSON `build`
    gives, so a page and its checks' data come from one fit."""
    fr, order, motion = win["frames"], win["order"], win["motion"]
    return {
        "match": {**once["match"], "period": int(fr.period.iloc[0]), "frame0": w.f0,
                  "clock0": float(fr.clock_s.iloc[0])},
        "kits": once["kits"],
        "players": player_rows(match, order),
        "avatar": once["avatar"],
        "motion": {"frames": w.p, "offset": w.p0 - float(pose.pose_frame(w.f0)),
                   "rotation": b64(win["packed"]), "shift": b64(motion.shift.astype(np.float32)),
                   "proportions": np.round(motion.proportions[:len(order)], 5).tolist(),
                   "correctives": b64(win["correctives"]),
                   "corrective_scale": win["corrective_scale"].tolist(),
                   "measured": b64(win["measured"].astype(np.uint8))},
        "xy": b64(np.rint(win["xy"] * 100).astype(np.int16)),
        "speed": b64(np.rint(np.nan_to_num(win["speed"]) * 100).astype(np.int16)),
        "ball": b64(np.rint(win["ball"] * 1000).astype(np.int32)),
        "flights": flights_data(win["flights"], win["on_flight"]),
        "events": win["events"],
        "goals": win["goals"],
        "offside": win["offside"],
        "xthreat_top": once["xthreat_top"],
        "vision": once["vision"],
        "mark": once["mark"],
    }
