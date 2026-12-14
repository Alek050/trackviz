"""An edited frame: players moved on it and flagged as not real, with what still recomputes.

`move` copies a frame with some players somewhere else, each one flagged in `Context.moved`, so
every layer knows: one that recomputes is computed on the moved positions and tagged moved, which
the renderers draw dashed, and one that does not is left out (`trackviz.layers.run`). A moved
player keeps the velocity he really had unless he is given one, so his speed is one he reached.
`real` is the way back: the frame as its scene serves it.

`displacement` says where each moved player really was and how far he stands from it. `origins`
and `arrows` are that as outputs a figure draws (`trackviz.viz.canvas.figure`): a dot where he
was, joined to him by a dashed line, and a dashed arrow for a velocity that was moved too.
`attributes` recomputes the provider's geometric attributes of the events under way on the players
as they stand, with the definitions `trackviz.recompute` cites.

    ctx = move(scene.at(frame_id), {player_id: (-32.5, 3.5)})
    canvas.figure(scene, ctx, [layers.get("accessible_space", dangerous=True)])
    attributes(ctx)                  # a row per event under way, by the provider's names
    real(ctx)                        # the frame nobody moved

The annealing over moved players is `trackviz.annealing`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from . import recompute
from .layers import Context, Mark, Marks, Paths

# a velocity as the cache carries it, centred for drawing and causal for models: each with its speed
VELOCITIES = (("vx", "vy", "vel"), ("vx_causal", "vy_causal", "vel_causal"))
_EVENT = ["event_id", "event_type", "player_id", "player_targeted_id", "player_in_possession_id",
          "attacking_side"]
_DISPLACEMENT = ["team", "x0", "y0", "x", "y", "metres", "vx0", "vy0", "vx", "vy",
                 "moved_velocity"]


def move(ctx: Context, to: Mapping[int, Sequence[float]]) -> Context:
    """A copy of the frame with each player of `to`, by player_id, at (x, y) in metres, or at
    (x, y, vx, vy) with that velocity in m/s too, every one of them flagged moved. A player given
    no velocity keeps the one he had; one given a velocity takes it wherever the frame carries
    one, for drawing and for models alike. A player who is not on the frame raises."""
    p = ctx.players.copy()
    row = {int(i): k for k, i in enumerate(p["player_id"].to_numpy())}
    unknown = sorted(int(i) for i in to if int(i) not in row)
    if unknown:
        raise KeyError(f"players {unknown} are not on frame {int(ctx.frame['frame_id'])}")
    spots = {int(pid): np.asarray(spot, float) for pid, spot in to.items()}
    for pid, spot in spots.items():
        if spot.shape not in ((2,), (4,)) or not np.isfinite(spot).all():
            raise ValueError(f"player {pid} moves to (x, y) or (x, y, vx, vy), finite numbers, "
                             f"not {spot.tolist()!r}")
    turned = any(len(s) == 4 for s in spots.values())
    names = ["x", "y"] + [c for trio in VELOCITIES for c in trio if turned and c in p]
    # written through each column's own array, so it keeps its type: the cache holds float32
    cols = {c: p[c].to_numpy().copy() for c in names}
    for pid, spot in spots.items():
        values = dict(zip(("x", "y"), spot))
        if len(spot) == 4:
            for trio in VELOCITIES:
                values |= dict(zip(trio, (*spot[2:], np.hypot(*spot[2:]))))
        for c, v in values.items():
            if c in cols:
                cols[c][row[pid]] = v
    for c, a in cols.items():
        p[c] = a
    return replace(ctx, players=p, moved=ctx.moved | frozenset(spots))


def real(ctx: Context) -> Context:
    """The real frame a moved one was made from, as its scene serves it: the way back."""
    if ctx.scene is None:
        raise ValueError("the real frame is the scene's: serve the frame from a "
                         "trackviz.scene.Scene")
    return ctx.scene.at(int(ctx.frame["frame_id"]))


def displacement(ctx: Context) -> pd.DataFrame:
    """Each moved player against the real frame, a row by player_id in the frame's order: his
    `team`, where he really was (x0, y0) and where he stands (x, y), the `metres` between them,
    the velocity he really had (vx0, vy0) and has (vx, vy), in m/s as a figure draws it, and
    `moved_velocity`, whether it was moved too. Empty on a real frame and on one with no scene to
    read the real frame from."""
    if not ctx.moved or ctx.scene is None:
        return pd.DataFrame(columns=_DISPLACEMENT, index=pd.Index([], name="player_id"),
                            dtype=float).astype({"team": object, "moved_velocity": bool})
    now, was = (c.players.set_index("player_id") for c in (ctx, real(ctx)))
    ids = [i for i in now.index if i in ctx.moved and i in was.index]
    out = pd.DataFrame({"team": now.loc[ids, "team"].astype(str)}, index=pd.Index(
        ids, name="player_id"))
    for col in ("x", "y", "vx", "vy"):
        for table, name in ((was, f"{col}0"), (now, col)):
            out[name] = table.loc[ids, col].to_numpy(float) if col in table else np.nan
    out["metres"] = np.hypot(out["x"] - out["x0"], out["y"] - out["y0"])
    out["moved_velocity"] = ~(np.isclose(out["vx"], out["vx0"], equal_nan=True)
                              & np.isclose(out["vy"], out["vy0"], equal_nan=True))
    return out[_DISPLACEMENT]


def origins(ctx: Context) -> Marks:
    """Where each moved player really was, as marks a figure draws under the players: a dot on
    the real spot and a line from it to where he stands, in his team's shirt, tagged moved so the
    line is dashed. None for a player moved onto his own spot, and none on a real frame."""
    d = displacement(ctx)
    d = d[d["metres"] > 0]
    lines = [Mark("line", np.array([(r.x0, r.y0), (r.x, r.y)]), team=r.team)
             for r in d.itertuples()]
    dots = [Mark("point", np.array([(r.x0, r.y0)]), team=r.team) for r in d.itertuples()]
    return Marks(marks=tuple(lines + dots), style="kit", provenance="moved")


def arrows(ctx: Context) -> Paths:
    """The velocity of each moved player whose velocity was moved too, as a path of one point,
    which a figure draws as an arrow, tagged moved so the arrow is a dashed outline. Empty where
    every moved player runs as he did."""
    d = displacement(ctx)
    d = d[d["moved_velocity"]]
    points = pd.DataFrame({"player_id": d.index.to_numpy(), "frame_id": int(ctx.frame["frame_id"]),
                           "x": d["x"].to_numpy(float), "y": d["y"].to_numpy(float),
                           "vx": d["vx"].to_numpy(float), "vy": d["vy"].to_numpy(float)})
    return Paths(points=points, style="kit", provenance="moved")


def attributes(ctx: Context) -> pd.DataFrame:
    """The provider's geometric attributes of the events under way at the frame, recomputed on
    the players as they stand in it, moved or not (`trackviz.recompute.event_attributes`): a row
    per event, by event_id, with its event_type and player_id, and each attribute under the
    provider's column name without its `_start`, missing where the event's type has none. The
    values are in the frame where the event's team attacks +x, as the provider's are. On a real
    frame they are the recomputation docs/data_specs/sample_sizes.md compares with the provider's
    values at each event's start; an event whose player is not on the frame is left out."""
    roster = ctx.match.roster
    keepers = set(roster["player_id"][roster["position"] == "GK"])
    team = ctx.players.set_index("player_id")["team"].astype(str)
    rows = {}
    if not ctx.events.empty:
        # only the columns read: with the whole events table itertuples gives up its names
        for e in ctx.events[_EVENT].itertuples(index=False):
            if e.player_id not in team.index:
                continue
            view = recompute.Scene.of(ctx.players, team[e.player_id], e.attacking_side, keepers)
            found = recompute.event_attributes(e, view, ctx.match.pitch_length)
            rows[e.event_id] = {"event_type": e.event_type, "player_id": e.player_id} | {
                k.removesuffix("_start"): v for k, v in found.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("event_id")
