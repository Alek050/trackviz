"""How real a window moves: the ball and the bodies as drawn, each against its threshold.

Each line printed is one check, read off what the page draws, with its threshold and PASS or FAIL:
the ball against the boots, the bodies and its own flights, and the bodies against the turf and the
pose's joints. The window is built as trackviz.viewer.data builds it, the clip by default or
`--window MATCH F0 F1`, on the GPU if there is one or on `--device`; `--save` keeps its arrays and
`--arrays` measures a kept set without fitting again, so the measures also run where a fit would
not. `--built MATCH STORE` measures every window of a whole match's build off its binaries, nothing
fitted, as the page draws it: the joins between windows and a scored ball held in the goal
included. Run in the trackviz environment, a build with the machine free.

The thresholds, fixed on the goal clip before any other window is read
(docs/research/checks/render3d_motion.prereg.md):

- a touch holds the ball's centre within TOUCH_M of a radius from the part it sits on, the boot
  or the body, and no frame has it nearer a body than a radius less INSIDE_M;
- nothing touching it, the ball gains at most GAIN_MPS across the turf;
- a kick's touch falls within EVENT_FRAMES of the provider's event, and the boot moves the way
  the ball leaves at the speed the largest ball-to-foot speed ratio reported asks, FOOT_RATIO
  (Kellis & Katis 2007, "Biomechanical characteristics and determinants of instep soccer kick");
- of the body-frames running at RUN_MPS or more, FLIGHT_SHARE or more are off the turf, no boot
  higher than FLIGHT_M, a bound read over the bodies that rest on their boots
  (render3d_motion.deviation-2026-11-30.md);
- a body is on the turf when its lowest boot point is under ON_M; a boot point under TURF_M
  slides past SLIDE_M a frame (2.5 m/s, far beyond a planted boot), and at most SLIDE_SHARE of
  the steps of a body on the turf have no still point;
- no measured body's shoulder line or hip line, as drawn, turns in space faster than TURN_DPS.

The ball off the body has a sheet of its own (docs/research/checks/render3d_contacts.prereg.md),
its thresholds written before the clip was read with it: at every contact the ball's velocity
changes by BOUNCE_MPS or more between the flight that brings it and the flight that takes it,
what gravity changes in a tenth of a second; that change does not point into the body the ball
meets, since a body pushes a ball and never pulls it; and at a touch in the air the ball's centre
stays a radius less INSIDE_M from the body of the player who makes it, on the frames round his
touch that the second line leaves out.

One line came after the sheet (render3d_motion.deviation-2026-11-20.md), its threshold set on the
clip: no vertex of a drawn body lies more than UNDER_M under the turf. Another reads a body
against itself, its bands and its threshold set on the clip (render3d_self.prereg.md): no foot,
shin or knee of a drawn body, the first SELF_BANDS bands of `trackviz.avatar.Avatar.through`,
lies more than SELF_M under the skin of its other leg; up the thighs, where one presses on the
other at every stride, the same reading is printed and decides nothing. And the bodies with no
pose have a line of their own, its thresholds read off the clip's measured bodies and fixed in
render3d_strides.prereg.md. Of those the tracking moves at MOVE_MPS or more: the faster boot
moves against the tracked point at under QUARTER of the body's speed on at most QUARTER_SHARE of
the body-frames, a boot reaches HALF of it over SECOND_SHARE or more of their whole seconds, and
their steps on the turf keep SLIDE_SHARE. LIMBS and PACES are reported beside it and decide
nothing: how fast twelve joints of the limbs, the head and the chest move against the root, over
the measured bodies and the ones with no pose at each pace.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from extract_pose import CLIP
from trackviz import avatar, ball as flight, kit, pose, strides
from trackviz.io import skillcorner as sc
from trackviz.offside import BALL_RADIUS_M, TOUCH_ENDS
from trackviz.viewer import Window, pack
from trackviz.viewer.data import (OWN_FRAMES, SEARCH, Bodies, at_pose, avatars, ball_as_drawn,
                                  bodies, bodies_as_drawn, carries, drawn_bodies, facing,
                                  kicks_of, left_boot, lend, playing, touches, tracking)

TOUCH_M, INSIDE_M, GAIN_MPS, EVENT_FRAMES, FOOT_RATIO = 0.02, 0.005, 0.05, 3, 1.65
BOUNCE_MPS = 1.0
RUN_MPS, FLIGHT_SHARE, FLIGHT_M, ON_M, TURF_M, SLIDE_M, SLIDE_SHARE = 4.0, 0.10, 0.10, 0.001, \
    0.02, 0.10, 0.15
TURN_DPS = 900.0
UNDER_M = 0.03
SELF_M, SELF_BANDS = 0.02, 3
MOVE_MPS, QUARTER, QUARTER_SHARE, HALF, SECOND_SHARE = 2.0, 0.25, 0.15, 0.5, 0.90
LIMBS =("l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_upleg", "r_upleg", "l_lowleg",
         "r_lowleg", "l_foot", "r_foot", "c_head", "c_spine3")
PACES = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, np.inf))
NEAR_M = 1.5        # bodies within this of the ball are skinned for its clearance
BANDS = ((0.0, 2.0, "walking"), (4.0, 6.0, "running"), (6.0, np.inf, "sprinting"))


def clearance(drawn: np.ndarray, av: avatar.Avatar, motion: avatar.Motion, n_players: int,
              own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P,) from the ball's centre to the nearest vertex of any body or boot within NEAR_M but
    the slot `own` (P,) of that frame, the player at whose feet the ball is (-1 for none), and
    (P,) to the nearest vertex of that player; inf where there is none."""
    root = motion.shift.reshape(len(drawn), n_players, 3)[..., :2]
    others, mine = np.full(len(drawn), np.inf), np.full(len(drawn), np.inf)
    k, n = np.nonzero(np.linalg.norm(root - drawn[:, None, :2], axis=-1) < NEAR_M)
    with torch.no_grad():
        for i in range(0, len(k), avatar.CHUNK):
            kk, nn = k[i:i + avatar.CHUNK], n[i:i + avatar.CHUNK]
            m = motion[kk * n_players + nn]
            v = torch.cat([av.skin(m), av.skin(m, boots=True)], 1)
            c = torch.as_tensor(drawn[kk], dtype=v.dtype, device=v.device)
            gap = (v - c[:, None]).norm(dim=-1).min(1).values.cpu().numpy()
            his = nn == own[kk]
            np.minimum.at(others, kk[~his], gap[~his])
            np.minimum.at(mine, kk[his], gap[his])
    return others, mine


def contacts_read(drawn: np.ndarray, contacts: list, as_drawn: Bodies) -> dict[str, np.ndarray]:
    """What the checks read of each contact, (pose frame, slot, the part the ball sits against):
    the unit way out of the body there, from the nearest point of that part, the boots or the
    whole body as drawn, to the ball's centre (C, 3); how far that point is (C,); and, for a
    touch in the air, the nearest the ball's centre comes to that player's own body within
    OWN_FRAMES of it (C,), inf at a boot."""
    normal, gap, clear = [], [], []
    for c, s, part in contacts:
        points = as_drawn.boots[c, s] if part == "boot" else as_drawn.points([c], [s], 1)[0]
        near = points[np.linalg.norm(points - drawn[c], axis=1).argmin()]
        gap.append(np.linalg.norm(drawn[c] - near))
        normal.append((drawn[c] - near) / max(gap[-1], 1e-9))
        span = np.arange(max(c - OWN_FRAMES, 0), min(c + OWN_FRAMES, len(drawn) - 1) + 1)
        clear.append(np.inf if part == "boot" else min(
            np.linalg.norm(body - drawn[k], axis=1).min()
            for k, body in zip(span, as_drawn.points(span, np.full(len(span), s), 1))))
    return {"contacts": np.array([(c, s) for c, s, _ in contacts]).reshape(-1, 2),
            "contact_part": np.array([part for _, _, part in contacts]),
            "contact_normal": np.array(normal).reshape(-1, 3),
            "contact_gap": np.array(gap), "contact_clear": np.array(clear)}


def window(w: Window, device: str | None = None) -> dict[str, np.ndarray]:
    """A window as trackviz.viewer.data builds it, as the arrays the checks read; its bodies
    fitted on `device`, the GPU if there is one when none is given."""
    match = sc.read_match(w.match_id)
    _, pl, order, xy, ball = tracking(match, w)
    index = {p: i for i, p in enumerate(order)}
    tracked = at_pose(xy, w)
    joints = pose.load_joints(w.match_id)
    rows = joints[joints.player_id.isin(index) & joints.nose_x.notna()
                  & joints.pose_frame_id.between(w.p0, w.p0 + w.p - 1)]
    k, n, body, err, lent = lend(strides.Library.load(), *bodies(rows, index, tracked, w),
                                 tracked, ball, w, order)
    velocity = np.nan_to_num(at_pose(np.stack([
        pl.pivot(index="frame_id", columns="player_id", values=c)[order].to_numpy()
        for c in ("vx", "vy")], -1), w))
    ev = sc.read_events(w.match_id)
    pp = ev[(ev.frame_end >= w.f0) & (ev.frame_start <= w.f1)
            & (ev.event_type == "player_possession")].sort_values(["frame_start", "event_id"])
    touched = touches(pp, index, w)
    av, motion, _, _, _ = avatars(kit.dress(avatar.Avatar.build(device)), k, n, body, err, tracked,
                                  facing(xy, ball, w), velocity, None, kicks_of(touched, w), lent)
    # the pose's own rows from here on: a lent row is no measure of its player
    k, n, body = k[~lent], n[~lent], body[~lent]
    _, _, boots, heads = bodies_as_drawn(av, motion, len(order))
    as_drawn = drawn_bodies(av, motion, len(order), boots, heads)
    drawn, met, flights, contacts, _ = ball_as_drawn(
        ball, tracked, touched, carries(pp, index, w), w,
        playing(sc.read_phases(w.match_id), w), as_drawn)
    with torch.no_grad():
        placed = torch.cat([av.forward(motion[i:i + avatar.CHUNK])[:, :, :3, 3]
                            for i in range(0, len(motion), avatar.CHUNK)]).cpu().numpy()
        depth = torch.cat([av.skin(motion[i:i + avatar.CHUNK])[..., 2].amin(1)
                           for i in range(0, len(motion), avatar.CHUNK)]).cpu().numpy()
    roster = match.roster.set_index("player_id")
    shape = (w.p, len(order))
    own = np.full(w.p, -1)
    for c, s, _ in met:
        own[max(c - OWN_FRAMES, 0):c + OWN_FRAMES + 1] = s
    gap, own_gap = clearance(drawn, av, motion, len(order), own)
    return {"ball": ball, "ball_at_pose": at_pose(ball, w), "drawn": drawn, "tracked": tracked,
            "measured": motion.measured.reshape(shape), "lift": motion.lift.reshape(shape),
            "boots": boots, "heads": heads, "depth": depth.reshape(shape),
            "through": av.through(motion).reshape(*shape, -1),
            "left": np.array(left_boot(av)), "joints_drawn": placed.reshape(*shape, -1, 3),
            "names": np.array(av.names), "body": body, "k": k, "n": n, "velocity": velocity,
            "met": np.array([(c, s) for c, s, _ in met]),
            "met_kind": np.array([kind for _, _, kind in met]),
            **contacts_read(drawn, contacts, as_drawn),
            "kicks": np.array([(s, c, f - w.f0) for (s, c), (_, f, _, _) in zip(
                kicks_of(touched, w), [t for t in touched if t[2] in TOUCH_ENDS])]).reshape(-1, 3),
            "span": np.array([(a, b) for a, b, _ in flights]).reshape(-1, 2),
            "node_of": np.concatenate([np.full(len(f.t), i) for i, (_, _, f) in
                                       enumerate(flights)]),
            **{f"node_{key}": np.concatenate([getattr(f, key) for _, _, f in flights])
               for key in ("t", "p", "v_in", "v_out")},
            "ball_gap": gap, "own_gap": own_gap,
            "name": np.array([roster.short_name[p] for p in order])}


def built(match_id: int, blob: bytes, av: avatar.Avatar) -> dict[str, np.ndarray]:
    """A window of a whole match's build as the page draws it, from its binary alone, as the
    arrays the checks read: its bodies from their packed rotations, roots and correctives on
    `av`, which skins with the match's basis; the ball as drawn, a scored one held in the goal;
    its touches, kicks and whole flights as built (the binary's `check`, trackviz.viewer.page);
    and the tracking from the cache. Nothing is fitted. A body's lift and the pose's own joints
    are not in a binary, so the lines that only print them leave them out."""
    meta, arrays, rot, extra = pack.decode(blob)
    wb = Window(match_id, *meta["build"])
    p, i0 = meta["pose_frames"], int(np.ceil(pose.pose_frame(meta["f0"]))) - wb.p0
    t0 = meta["f0"] - wb.f0
    match = sc.read_match(match_id)
    _, pl, order, xy, ball = tracking(match, wb)
    assert [int(x) for x in order] == meta["players"]
    n = len(order)
    velocity = np.nan_to_num(at_pose(np.stack([
        pl.pivot(index="frame_id", columns="player_id", values=c)[order].to_numpy()
        for c in ("vx", "vy")], -1), wb))[i0:i0 + p]
    motion = avatar.Motion(rot.reshape(p * n, -1, 4), arrays["shift"].reshape(-1, 3) / 1e4,
                           np.tile(meta["proportions"], (p, 1)),
                           arrays["measured"].astype(bool).ravel(),
                           (arrays["correctives"] * np.array(meta["corrective_scale"],
                                                              np.float32)).reshape(p * n, -1))
    _, _, boots, heads = bodies_as_drawn(av, motion, n)
    drawn = arrays["ball"] / 1000
    check = extra["check"]
    met = [(c, s) for c, s, _ in check["touches"]]
    with torch.no_grad():
        placed = torch.cat([av.forward(motion[i:i + avatar.CHUNK])[:, :, :3, 3]
                            for i in range(0, len(motion), avatar.CHUNK)]).cpu().numpy()
        depth = torch.cat([av.skin(motion[i:i + avatar.CHUNK])[..., 2].amin(1)
                           for i in range(0, len(motion), avatar.CHUNK)]).cpu().numpy()
    own = np.full(p, -1)
    for c, s in met:
        own[max(c - OWN_FRAMES, 0):c + OWN_FRAMES + 1] = s
    gap, own_gap = clearance(drawn, av, motion, n, own)
    rows = check["flights"]
    roster = match.roster.set_index("player_id")
    shape = (p, n)
    return {"ball": ball[t0:], "ball_at_pose": at_pose(ball, wb)[i0:i0 + p], "drawn": drawn,
            "tracked": at_pose(xy, wb)[i0:i0 + p], "measured": motion.measured.reshape(shape),
            "boots": boots, "heads": heads, "depth": depth.reshape(shape),
            "through": av.through(motion).reshape(*shape, -1),
            "left": np.array(left_boot(av)), "joints_drawn": placed.reshape(*shape, -1, 3),
            "names": np.array(av.names), "velocity": velocity,
            "met": np.array(met).reshape(-1, 2),
            "met_kind": np.array([kind for _, _, kind in check["touches"]]),
            **(contacts_read(drawn, [tuple(x) for x in check["contacts"]],
                             drawn_bodies(av, motion, n, boots, heads))
               if "contacts" in check else {}),
            "kicks": np.array(check["kicks"]).reshape(-1, 3),
            "span": np.array([(r["from"], r["to"]) for r in rows]).reshape(-1, 2),
            "node_of": np.concatenate([np.full(len(r["t"]), i) for i, r in enumerate(rows)]
                                      or [np.zeros(0, int)]),
            **{f"node_{key}": np.concatenate([np.array(r[key], float) for r in rows]
                                             or [np.zeros((0, 3) if key != "t" else 0)])
               for key in ("t", "p", "v_in", "v_out")},
            "ball_gap": gap, "own_gap": own_gap,
            "name": np.array([roster.short_name[q] for q in order])}


def flights_of(d: dict[str, np.ndarray]) -> list[tuple[int, int, flight.Flight]]:
    """The window's flights from its kept nodes: (first pose frame, last, the flight)."""
    return [(int(a), int(b), flight.Flight(*(d[f"node_{key}"][d["node_of"] == i]
                                             for key in ("t", "p", "v_in", "v_out"))))
            for i, (a, b) in enumerate(d["span"])]


def verdict(ok: bool, text: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {text}")
    return bool(ok)


def ball_lines(d: dict[str, np.ndarray]) -> list[bool]:
    """The ball: against the body at each touch, clear of every body, never faster with nothing
    touching it, slower after a bounce, down on the turf at one, and how far off the tracking."""
    drawn, tracked, met, kind = d["drawn"], d["ball_at_pose"], d["met"], d["met_kind"]
    fps, flights, out = pose.POSE_FPS, flights_of(d), []
    # a touch in the air is read against the player's whole body: a ball under his head comes
    # off his shoulder or his chest; a kept set of arrays with no contacts is of the code that
    # named such a touch a header
    off_body = ({(int(c), int(s)): g for (c, s), g, part in zip(
        d["contacts"], d["contact_gap"], d["contact_part"]) if part != "boot"}
        if "contacts" in d else
        {(int(c), int(s)): d["own_gap"][c] for (c, s), k in zip(met, kind) if k == "header"})
    gap = np.array([off_body.get((int(c), int(s)),
                                 np.linalg.norm(d["boots"][c, s] - drawn[c], axis=1).min())
                    for c, s in met])
    out.append(verdict(bool((np.abs(gap - BALL_RADIUS_M) <= TOUCH_M).all()),
                       f"the ball meets the body at {len(gap)} touches, its centre "
                       f"{gap.min() * 100:.1f} to {gap.max() * 100:.1f} cm from the boot, or from "
                       f"the body in the air (a radius is {BALL_RADIUS_M * 100:.0f}, within "
                       f"{TOUCH_M * 100:.0f})"))
    inside = np.flatnonzero(d["ball_gap"] < BALL_RADIUS_M - INSIDE_M)
    grazed = np.flatnonzero(d["own_gap"] < BALL_RADIUS_M - INSIDE_M)
    out.append(verdict(len(inside) == 0,
                       f"the ball's centre is nearer a body than its radius on {len(inside)} of "
                       f"{len(drawn)} frames: "
                       f"{[(int(i), round(float(d['ball_gap'][i]) * 100, 1)) for i in inside]}; "
                       f"not counted, the player at whose feet it is within {OWN_FRAMES} frames "
                       f"of his touch, whose own body it overlaps on {len(grazed)}: "
                       f"{[(int(i), round(float(d['own_gap'][i]) * 100, 1)) for i in grazed]}"))
    gains, hops = [], []
    for a, b, f in flights:
        across = np.linalg.norm(f.velocity(np.linspace(0, f.t[-1], 40 * (b - a) + 1))[:, :2],
                                axis=1)
        gains.append(float((across - np.minimum.accumulate(across)).max()))
        # a whole match's flight can start before its window or end after it: its bounces on
        # the window's frames are the window's
        hops += [(a + f.t[i] * fps, np.linalg.norm(f.v_in[i, :2]), np.linalg.norm(f.v_out[i, :2]),
                  np.linalg.norm(f.v_in[i]), np.linalg.norm(f.v_out[i]), f.p[i, 2]) for i in
                 f.bounces if 0 <= round(a + f.t[i] * fps) < len(drawn)]
    out.append(verdict(max(gains, default=0.0) <= GAIN_MPS,
                       f"nothing touching it, the ball gains at most {max(gains, default=0):.3f} "
                       f"m/s across the turf over {len(flights)} flights (up to {GAIN_MPS})"))
    hops = np.array(hops).reshape(-1, 6)
    out.append(verdict(bool((hops[:, 2] <= hops[:, 1] + 1e-9).all()
                            and (hops[:, 4] < hops[:, 3]).all()),
                       f"{len(hops)} bounces, none faster after it; across the turf "
                       + "; ".join(f"{h[1]:.1f} to {h[2]:.1f} m/s at {h[0]:.1f}" for h in hops)))
    low = [100 * (drawn[int(round(h[0])), 2] - BALL_RADIUS_M) for h in hops]
    out.append(verdict(bool((np.abs(hops[:, 5] - BALL_RADIUS_M) < 1e-6).all()),
                       f"every bounce of the flights lands on the turf, where the page draws it "
                       f"from the flight; on the nearest of the window's {fps:.0f} samples a "
                       f"second the ball's underside is {min(low, default=0):.1f} to "
                       f"{max(low, default=0):.1f} cm over it"))
    out += off_the_body(d, flights)
    off = np.linalg.norm(drawn[:, :2] - tracked[:, :2], axis=1)
    print(f"      drawn off the tracking across the turf by a median {np.median(off):.2f} and at "
          f"most {off.max():.2f} m, in height by at most "
          f"{np.abs(drawn[:, 2] - tracked[:, 2]).max():.2f}")
    return out


def off_the_body(d: dict[str, np.ndarray], flights: list[tuple]) -> list[bool]:
    """The ball off the body, at every contact with a flight either side of it: how much its
    velocity changes there, the angle of that change to the way out of the body, and at a touch
    in the air how near its centre comes to the toucher's own body round it. A contact at the
    edge of what is drawn, or with the ball in a player's hands or out of play beside it, has
    no flight on one side and is not read."""
    if "contacts" not in d:
        print("      the ball off the body: not read, these arrays keep no contacts")
        return []
    comes, goes = {b: f for _, b, f in flights}, {a: f for a, _, f in flights}
    rows = []
    for (c, s), part, normal, clear in zip(d["contacts"], d["contact_part"], d["contact_normal"],
                                           d["contact_clear"]):
        if c in comes and c in goes:
            dv = goes[c].v_out[0] - comes[c].v_in[-1]
            size = float(np.linalg.norm(dv))
            angle = float(np.degrees(np.arccos(np.clip(dv @ normal / max(size, 1e-9), -1, 1))))
            rows.append((int(c), str(d["name"][s]), str(part), size, angle, float(clear)))
    if not rows:
        print("      the ball off the body: not read, no contact has a flight either side")
        return []
    size, angle = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    clear = np.array([r[5] for r in rows])
    failed = [(c, who, part, round(dv, 1), round(a), round(g * 100, 1))
              for c, who, part, dv, a, g in rows
              if dv < BOUNCE_MPS or a >= 90 or g < BALL_RADIUS_M - INSIDE_M]
    air = np.isfinite(clear)
    return [verdict(not failed,
                    f"the ball comes off the body at {len(rows)} contacts with a flight either "
                    f"side, {air.sum()} of them in the air: its velocity changes by "
                    f"{size.min():.1f} m/s at the least ({BOUNCE_MPS:g} or more) and "
                    f"{np.median(size):.1f} at the median, at {angle.max():.0f} degrees from the "
                    f"way out of the body at the most (under 90)"
                    + (f"; in the air its centre comes no nearer the toucher's own body than "
                       f"{clear[air].min() * 100:.1f} cm within {OWN_FRAMES} frames of his touch "
                       f"(a radius is {BALL_RADIUS_M * 100:.0f})" if air.any() else "")
                    + (f"; failing (pose frame, player, part, m/s, degrees, cm): {failed}"
                       if failed else ""))]


def strike_lines(d: dict[str, np.ndarray]) -> list[bool]:
    """Each kick: its touch against the provider's event, and its boot's speed the way the ball
    leaves against what a ball that fast asks of a boot."""
    boots, left, fps, out = d["boots"], int(d["left"]), pose.POSE_FPS, []
    step = np.diff(d["ball"][:, :2], axis=0) * sc.FPS
    part = ({(int(c), int(s)): str(p) for (c, s), p in zip(d["contacts"], d["contact_part"])}
            if "contacts" in d else {})
    for slot, event, tracked in d["kicks"]:
        mine = [c for (c, s), k in zip(d["met"], d["met_kind"]) if s == slot and k in TOUCH_ENDS]
        if not mine:              # a whole match's window can cut a kick from its touch
            continue
        c = min(mine, key=lambda x: abs(x - event))
        if part.get((int(c), int(slot)), "boot") != "boot":
            # a header or a pass by hand has no striking boot: its touch against the event alone
            out.append(verdict(abs(c - event) <= EVENT_FRAMES,
                               f"kick by {d['name'][slot]}: the touch {c - event:+d} pose frames "
                               f"from the event (within {EVENT_FRAMES}); off his "
                               f"{part[(int(c), int(slot))]}, no boot to read"))
            continue
        # the ball's speeds are the tracking's own, so the check does not lean on the fit
        way, speed = flight.leaving(d["ball"], int(tracked), sc.FPS)
        before = step[max(tracked - round(flight.LEAVE_S * sc.FPS), 0):max(tracked - 1, 1)]
        came = float(before.mean(0) @ way) if len(before) else 0.0
        asked = (speed + (FOOT_RATIO - 1) * max(came, 0.0)) / FOOT_RATIO
        span = np.arange(max(c - 1, 0), min(c + 1, len(boots) - 1) + 1)
        each = [boots[span, slot, :left], boots[span, slot, left:]]
        fastest = max(float((((part[-1] - part[0]) / ((len(span) - 1) / fps))[:, :2] @ way).max())
                      for part in each)
        out.append(verdict(abs(c - event) <= EVENT_FRAMES and fastest >= asked,
                           f"kick by {d['name'][slot]}: the touch {c - event:+d} pose frames from "
                           f"the event (within {EVENT_FRAMES}); the boot moves the ball's way at "
                           f"{fastest:.1f} m/s, the ball leaves at {speed:.1f} and came at "
                           f"{came:.1f}, which asks {asked:.1f} or more of the boot"))
    return out


def body_lines(d: dict[str, np.ndarray]) -> list[bool]:
    """The bodies: whether a runner leaves the turf, whether a boot on the turf stays put, the
    fastest turn, the pose's own heights and the bodies with no pose."""
    measured, boots, fps = d["measured"], d["boots"], pose.POSE_FPS
    lift = d.get("lift")
    speed = np.linalg.norm(d["velocity"], axis=-1)
    low, out = boots[..., 2].min(-1), []
    running = measured & (speed >= RUN_MPS)
    up = float((low[running] > ON_M).mean()) if running.any() else 0.0
    # a body gone to ground rests on a knee or a hip, its boots up by right, so the bound on the
    # boots is read over the bodies that rest on them, and as the sheet words it beside
    # (render3d_motion.deviation-2026-11-30.md); a kept set of arrays with no depth is of the
    # sheet's code, which sets every body down by its boots
    rests = d["depth"] + TURF_M < low if "depth" in d else np.zeros(low.shape, bool)
    out.append(verdict(up >= FLIGHT_SHARE and low[~rests].max() <= FLIGHT_M,
                       f"of {running.sum()} body-frames at {RUN_MPS:g} m/s or more, {up:.0%} are "
                       f"off the turf ({FLIGHT_SHARE:.0%} or more asked); over the bodies that "
                       f"rest on their boots the highest boot stands "
                       f"{low[~rests].max() * 100:.1f} cm over it (up to {FLIGHT_M * 100:.0f}), "
                       f"{rests.sum()} body-frames resting on another part"
                       + ("" if lift is None else
                          f"; {(lift > 0).mean():.1%} of all body-frames in a flight")))
    worded = up >= FLIGHT_SHARE and low.max() <= FLIGHT_M
    print(f"      {'PASS' if worded else 'FAIL'} as the sheet words it, over every body: the "
          f"highest boot stands {low.max() * 100:.1f} cm over the turf")
    if "depth" in d:
        f, n = np.unravel_index(d["depth"].argmin(), d["depth"].shape)
        out.append(verdict(d["depth"].min() >= -UNDER_M,
                           f"the deepest vertex of a drawn body lies "
                           f"{-d['depth'].min() * 100:.1f} cm under the turf, {d['name'][n]} at "
                           f"pose frame {f} (up to {UNDER_M * 100:.0f}); over {UNDER_M * 100:.0f} "
                           f"cm under it on {(d['depth'] < -UNDER_M).sum()} of {d['depth'].size} "
                           f"body-frames"))
    if "through" in d:
        deep, thighs = (part.max(-1) for part in np.split(d["through"], [SELF_BANDS], axis=-1))
        f, n = np.unravel_index(deep.argmax(), deep.shape)
        over = deep > SELF_M
        out.append(verdict(not over.any(),
                           f"the deepest a foot, a shin or a knee of a drawn body lies under the "
                           f"skin of its other leg is {deep.max() * 100:.1f} cm, {d['name'][n]} at "
                           f"pose frame {f}, in the "
                           f"{avatar.LEG_BANDS[int(d['through'][f, n, :SELF_BANDS].argmax())]} "
                           f"(up to {SELF_M * 100:.0f}); over it on {over.sum()} of {deep.size} "
                           f"body-frames, {(over & measured).sum()} of them measured; up the "
                           f"thighs, where one presses on the other, over it on "
                           f"{(thighs > SELF_M).mean():.0%} of them"))

    def steps(of: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Over the steps `of` flags: how far the stillest boot point under TURF_M on both frames
        travels, which steps have such a point, and which of those are of a body on the turf."""
        down = (boots[1:, ..., 2] < TURF_M) & (boots[:-1, ..., 2] < TURF_M) & of[..., None]
        step = np.where(down, np.linalg.norm(boots[1:, ..., :2] - boots[:-1, ..., :2], axis=-1),
                        np.inf)
        held = np.isfinite(step.min(-1))
        return step.min(-1), held, held & (low[1:] < ON_M) & (low[:-1] < ON_M)

    both = measured[1:] & measured[:-1]
    still, has, on = steps(both)
    share = float((still[on] > SLIDE_M).mean())

    def sliding(lo: float, hi: float) -> float:
        band = on & (speed[1:] >= lo) & (speed[1:] < hi)
        return float((still[band] > SLIDE_M).mean()) if band.any() else float("nan")

    out.append(verdict(share <= SLIDE_SHARE,
                       f"a boot of a body on the turf: its stillest point moves a median "
                       f"{np.median(still[on]) * 1000:.1f} mm a frame, and over "
                       f"{SLIDE_M * 100:.0f} cm on {share:.0%} of {on.sum()} steps (up to "
                       f"{SLIDE_SHARE:.0%}); "
                       + "; ".join(f"{label} {sliding(lo, hi):.0%}" for lo, hi, label in BANDS)
                       + f"; counting the steps in a flight too, "
                       f"{(still[has] > SLIDE_M).mean():.0%} of {has.sum()}"))
    names, placed = list(d["names"]), d["joints_drawn"].astype(float)
    turn = np.zeros(both.shape)
    for left, right in (("l_uparm", "r_uparm"), ("l_upleg", "r_upleg")):
        line = placed[:, :, names.index(left)] - placed[:, :, names.index(right)]
        line /= np.linalg.norm(line, axis=-1, keepdims=True)
        # by the chord: the arccos of a dot product near 1 reads float32's rounding as a turn
        chord = np.linalg.norm(np.diff(line, axis=0), axis=-1)
        turn = np.maximum(turn, np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1))) * fps)
    turn = np.where(both, turn, 0.0)
    f, n = np.unravel_index(turn.argmax(), turn.shape)
    over = np.argwhere(turn > TURN_DPS)
    who = {str(d["name"][i]): int((over[:, 1] == i).sum()) for i in np.unique(over[:, 1])}
    out.append(verdict(len(over) == 0,
                       f"the fastest turn of a measured body's shoulder or hip line as drawn is "
                       f"{turn.max():.0f} deg/s, {d['name'][n]} at pose frame {f + 1} (up to "
                       f"{TURN_DPS:.0f}); over it on {len(over)} of {both.sum()} steps "
                       f"{who if who else ''}; 99% of steps under "
                       f"{np.percentile(turn[both], 99):.0f}"))
    if "body" in d:
        feet = [pose.JOINTS.index(j) for j in ("lHeel", "rHeel", "lBigToe", "rBigToe")]
        seen = np.nanmin(d["body"][:, feet, 2], axis=1)
        print(f"      the pose's lowest foot joint stands {np.nanpercentile(seen, 1):.2f} / "
              f"{np.nanmedian(seen):.2f} / {np.nanpercentile(seen, 99):.2f} m over the pitch "
              f"(p1, median, p99)")
    lost, moving = ~measured, ~measured & (speed >= MOVE_MPS)
    print(f"      {lost.mean():.1%} of body-frames have no pose, "
          f"{moving.sum() / max(lost.sum(), 1):.0%} of them at {MOVE_MPS:g} m/s or more")
    # how lively a body is, whatever it does: its limbs' speed against its root
    limbs = placed[:, :, [names.index(j) for j in LIMBS]] - placed[:, :, [names.index("root")]]
    lively = np.linalg.norm(np.gradient(limbs, axis=0), axis=-1).mean(-1) * fps
    print("      limbs against the root, median m/s, measured and with no pose, by the body's "
          "speed: " + "; ".join(
              f"{lo:g} to {hi:g} m/s " + " and ".join(
                  f"{np.median(lively[rows & (speed >= lo) & (speed < hi)]):.2f}"
                  if (rows & (speed >= lo) & (speed < hi)).any() else "none"
                  for rows in (measured, lost)) for lo, hi in PACES))
    if not moving.any():
        print("      every player moves: not read, no body with no pose moves that fast")
        return out
    side = int(d["left"])
    feet = np.stack([boots[:, :, :side, :2].mean(2), boots[:, :, side:, :2].mean(2)], 2)
    against = np.linalg.norm(np.gradient(feet - d["tracked"][:, :, None], axis=0), axis=-1) * fps
    part = against.max(-1) / np.maximum(speed, 1e-9)
    second = round(fps)
    best = np.array([part[i:i + second, n].max() for n in range(part.shape[1])
                     for i in range(len(part) - second + 1) if moving[i:i + second, n].all()])
    reach = float((best >= HALF).mean()) if len(best) else float("nan")
    drag = float((part[moving] < QUARTER).mean())
    still, _, on = steps(moving[1:] & moving[:-1])
    slide = float((still[on] > SLIDE_M).mean()) if on.any() else float("nan")
    out.append(verdict(drag <= QUARTER_SHARE and len(best) > 0 and reach >= SECOND_SHARE
                       and on.any() and slide <= SLIDE_SHARE,
                       f"every player moves: of {moving.sum()} body-frames with no pose at "
                       f"{MOVE_MPS:g} m/s or more, the faster boot moves against the tracked "
                       f"point at under {QUARTER:.0%} of the body's speed on {drag:.0%} (up to "
                       f"{QUARTER_SHARE:.0%}); over {reach:.0%} of {len(best)} whole seconds of "
                       f"them a boot reaches {HALF:.0%} of it ({SECOND_SHARE:.0%} or more); of "
                       f"their {on.sum()} steps on the turf {slide:.0%} have no still boot "
                       f"point (up to {SLIDE_SHARE:.0%})"))
    # the other reading, over every step with no pose, moving or not, given beside the sheet's
    # (render3d_strides.deviation-2026-12-01.md)
    still, _, on = steps(lost[1:] & lost[:-1])
    print(f"      over every step of a body with no pose on the turf, moving or not, "
          f"{(still[on] > SLIDE_M).mean() if on.any() else float('nan'):.0%} of {on.sum()} "
          f"have no still boot point")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arrays", help="measure these kept arrays instead of building a window")
    parser.add_argument("--save", help="keep the window's arrays in this .npz")
    parser.add_argument("--window", nargs=3, type=int, metavar=("MATCH", "F0", "F1"),
                        help="build this window instead of the clip")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        help="where the bodies are fitted; the GPU if there is one by default")
    parser.add_argument("--built", nargs=2, metavar=("MATCH", "STORE"),
                        help="measure every window a whole match's build wrote into STORE, as "
                             "the page draws it, with nothing fitted")
    args = parser.parse_args()
    if args.built:
        whole(int(args.built[0]), Path(args.built[1]), args.device)
        return
    if args.arrays:
        d = dict(np.load(args.arrays, allow_pickle=True))
    else:
        d = window(Window(*args.window) if args.window else CLIP, args.device)
        if args.device != "cpu" and torch.cuda.is_available():
            print(f"built on the GPU, {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB of "
                  f"its memory allocated at most")
        else:
            print("built on the CPU")
    if args.save:
        np.savez_compressed(args.save, **d)
    passed = ball_lines(d) + strike_lines(d) + body_lines(d)
    print(f"{sum(passed)} of {len(passed)} checks pass; search of a touch {SEARCH} pose frames "
          f"either side of its event")


def whole(match_id: int, store: Path, device: str | None = None) -> None:
    """Every window of a whole match's build in `store`, one after another, its lines under its
    number and frames, and at the end how many windows pass every line and which lines fail
    where."""
    av = kit.dress(avatar.Avatar.build(device)).with_correctives(
        torch.as_tensor(np.load(store / "basis.npy").astype(np.float32)))
    failed = {}
    files = sorted(store.glob("w_*.bin"))
    for path in files:
        blob = path.read_bytes()
        meta = pack.header(blob)["meta"]
        print(f"── window {meta['number']}: tracking frames {meta['f0']}-{meta['end']} ──")
        d = built(match_id, blob, av)
        passed = ball_lines(d) + strike_lines(d) + body_lines(d)
        print(f"{sum(passed)} of {len(passed)} checks pass", flush=True)
        if not all(passed):
            failed[meta["number"]] = len(passed) - sum(passed)
    print(f"{len(files) - len(failed)} of {len(files)} windows pass every line; failing lines by "
          f"window: {failed}")


if __name__ == "__main__":
    main()
