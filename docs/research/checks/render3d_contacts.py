"""The ball off the body: what the tracking's own ball says of a touch, read before the 3D
viewer's contacts and their check were fixed (render3d_contacts.prereg.md).

A free ball only slows along its own way and falls, so what its velocity gains or turns is a
touch (trackviz.ball.changes). `--look` reads, over the matches with body pose and with no body
fitted, the figures the viewer's contacts take their constants from: how much the ball's
velocity changes with no touch near, at the events' kicks and at their receptions; how far the
events' frames lie from the ball's own change; how many changes no event lists; and how far the
tracked ball lies from the player who plays it. The window the sheet confirms on, with FRINGE
frames either side, is left out of every figure. `--figure PNG` draws the first two.

    python docs/research/checks/render3d_contacts.py --look > render3d_contacts.txt
"""
import argparse

import numpy as np

from trackviz import ball as flight
from trackviz import cache, phases, pose
from trackviz.io import skillcorner as sc
from trackviz.offside import TOUCH_ENDS

CONFIRM, FRINGE = (1925299, 44214, 44290), 10
NEAR = 3                                     # frames either side of an event read as its touch
REACH_Q = (95, 90)                           # the share of kicks and of headers the reach holds


def match(match_id: int) -> dict[str, np.ndarray]:
    """A match's tracked ball, frame by frame, with what a touch does to it and what the events
    list: across and up (trackviz.ball.changes), whether the ball is read, in play and within
    NEAR of a listed touch, the frames of the events' receptions and kicks, the headers among
    the kicks, and the tracked ball's distance to the player of each."""
    frames = cache.load(match_id, "frames").sort_values("frame_id")
    fid = frames.frame_id.to_numpy()
    xyz = frames[["ball_x", "ball_y", "ball_z"]].to_numpy(float)
    ok = np.isfinite(xyz).all(1)
    if match_id == CONFIRM[0]:
        ok &= (fid < CONFIRM[1] - FRINGE) | (fid > CONFIRM[2] + FRINGE)
    across, up = np.zeros(len(fid)), np.zeros(len(fid))
    cut = np.flatnonzero((np.diff(fid) != 1) | ~ok[1:] | ~ok[:-1]) + 1
    for run in np.split(np.arange(len(fid)), cut):
        if ok[run].all():
            across[run], up[run] = flight.changes(xyz[run], sc.FPS)
    lookup, _ = phases.frame_lookup(sc.read_phases(match_id))
    at = {int(f): i for i, f in enumerate(fid)}
    ev = sc.read_events(match_id)
    pp = ev[(ev.event_type == "player_possession") & ev.frame_start.isin(fid[ok])
            & ev.frame_end.isin(fid[ok])]
    kicks = pp[pp.end_type.isin(TOUCH_ENDS)]
    where = cache.load(match_id).set_index(["frame_id", "player_id"])[["x", "y"]]

    def reach(rows: object, column: str) -> np.ndarray:
        keys = list(zip(rows[column].astype(int), rows.player_id.astype(int)))
        ball = xyz[[at[f] for f, _ in keys], :2]
        return np.linalg.norm(where.reindex(keys).to_numpy() - ball, axis=1)

    listed = np.zeros(len(fid), bool)
    for f in np.r_[pp.frame_start, kicks.frame_end].astype(int):
        listed[max(at[f] - NEAR, 0):at[f] + NEAR + 1] = True
    return {"fid": fid, "xyz": xyz, "ok": ok, "across": across, "up": up, "listed": listed,
            "in_play": np.where(fid < len(lookup), lookup[np.minimum(fid, len(lookup) - 1)],
                                -1) >= 0,
            "starts": np.array([at[f] for f in pp.frame_start.astype(int)]),
            "kicks": np.array([at[f] for f in kicks.frame_end.astype(int)]),
            "header": kicks.is_header.eq(True).to_numpy(),
            "low": xyz[[at[f] for f in kicks.frame_end.astype(int)], 2] < flight.AIRBORNE_M,
            "reach": reach(kicks, "frame_end")}


def near(signal: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """The most `signal` reads within NEAR frames of each of `frames`."""
    return np.array([signal[max(i - NEAR, 0):i + NEAR + 1].max() for i in frames])


def look(match_id: int) -> None:
    d = match(match_id)
    ok, across = d["ok"], d["across"]
    minutes = ok.sum() / sc.FPS / 60
    note = (f", frames {CONFIRM[1] - FRINGE} to {CONFIRM[2] + FRINGE} left out"
            if match_id == CONFIRM[0] else "")
    print(f"══ {match_id}: {ok.sum()} frames with the ball, {minutes:.0f} min{note}; "
          f"{len(d['starts'])} possessions, {len(d['kicks'])} of them end in a pass, a shot or a "
          f"clearance, {d['header'].sum()} of those marked as headers ══")
    free = across[ok & ~d["listed"]]
    print(f"  with no listed touch within {NEAR} frames ({len(free)} frames) the ball's velocity "
          f"across the turf gains or turns a median {np.median(free):.2f}, p90 "
          f"{np.percentile(free, 90):.2f} and p99 {np.percentile(free, 99):.2f} m/s")
    for label, frames in (("receptions", d["starts"]), ("kicks", d["kicks"])):
        v = near(across, frames)
        print(f"  within {NEAR} frames of the events' {label}: p10 {np.percentile(v, 10):.1f}, "
              f"p25 {np.percentile(v, 25):.1f}, median {np.median(v):.1f} m/s; under "
              f"{flight.TOUCH_MPS:g} m/s {(v < flight.TOUCH_MPS).mean():.0%}, under "
              f"{flight.CHANGE_MPS:g} m/s {(v < flight.CHANGE_MPS).mean():.0%}")
    both = np.maximum(across, d["up"])
    peaks = flight.peaks(np.where(ok, both, 0.0), flight.CHANGE_MPS)
    clear = np.array([i for i in d["kicks"] if both[max(i - NEAR, 0):i + NEAR + 1].max()
                      >= flight.CHANGE_MPS])
    offset = np.array([peaks[np.abs(peaks - i).argmin()] - i for i in clear])
    print(f"  from a kick's event to the ball's nearest change of {flight.CHANGE_MPS:g} m/s or "
          f"more ({len(clear)} kicks with one within {NEAR} frames): the same frame "
          f"{(offset == 0).mean():.0%}, within 1 frame {(np.abs(offset) <= 1).mean():.0%}, "
          f"within 2 {(np.abs(offset) <= 2).mean():.0%}; the change before the event "
          f"{(offset < 0).mean():.0%}, after it {(offset > 0).mean():.0%}")
    unlisted = peaks[~d["listed"][peaks]]
    played = unlisted[d["in_play"][unlisted]]
    print(f"  changes of {flight.CHANGE_MPS:g} m/s or more with no listed touch within {NEAR} "
          f"frames: {len(unlisted)}, {len(unlisted) / minutes:.1f} a minute; with the ball in "
          f"play {len(played)}, {len(played) / minutes:.1f} a minute")
    turf, head = d["reach"][d["low"] & ~d["header"]], d["reach"][d["header"]]
    for label, v, q in (("kicks with the ball on the turf", turf, REACH_Q[0]),
                        ("kicks marked as headers", head, REACH_Q[1])):
        v = v[np.isfinite(v)]
        print(f"  the tracked ball to the tracked point of the player who plays it, {label} "
              f"(n={len(v)}): median {np.median(v):.2f}, p90 {np.percentile(v, 90):.2f}, p95 "
              f"{np.percentile(v, 95):.2f} m; p{q}, what the viewer's reach takes, "
              f"{np.percentile(v, q):.2f} m")


def figure(path: str) -> None:
    """The last pose match: left, the tracked ball's height through the keeper's long kick and
    the three headers that follow it, with the events' frames; right, what the ball's velocity
    gains or turns beside the events' kicks, beside their receptions and with no touch near."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = match(pose.matches()[-1])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    span = (d["fid"] >= 110) & (d["fid"] <= 225)
    left.plot(d["fid"][span] / sc.FPS, d["xyz"][span, 2], color="#3480fc", lw=2)
    for i in d["kicks"][(d["fid"][d["kicks"]] >= 110) & (d["fid"][d["kicks"]] <= 225)]:
        left.axvline(d["fid"][i] / sc.FPS, color="0.6", lw=1, ls="--")
    left.axhspan(1.5, 2.6, color="0.9", zorder=0)
    left.set(xlabel="seconds from the kick-off", ylabel="the tracked ball's height, m",
             title="A long kick and three headers: the events' frames (dashed)\nand a head's "
                   "height, standing or jumping (grey)")
    bins = np.linspace(0, 25, 51)
    for values, label, colour in (
            (d["across"][d["ok"] & ~d["listed"]], "no listed touch near", "0.5"),
            (near(d["across"], d["starts"]), "the events' receptions", "#3480fc"),
            (near(d["across"], d["kicks"]), "the events' kicks", "#f05465")):
        right.hist(np.clip(values, 0, 25), bins=bins, density=True, histtype="step", lw=2,
                   color=colour, label=f"{label} (n={len(values)}, median {np.median(values):.1f})")
    right.axvline(flight.TOUCH_MPS, color="k", lw=1, ls="--")
    right.axvline(flight.CHANGE_MPS, color="k", lw=1, ls=":")
    right.set(yscale="log", ylabel="density",
              xlabel="what the tracked ball's velocity gains or turns, m/s",
              title="A touch shows in the ball's own velocity")
    right.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--look", action="store_true", help="print the figures of each match")
    parser.add_argument("--figure", metavar="PNG", help="draw the first match's figure")
    args = parser.parse_args()
    if args.look:
        for m in pose.matches():
            look(m)
    if args.figure:
        figure(args.figure)
