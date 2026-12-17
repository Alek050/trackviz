"""What the page needs to work a layer out again on a frame with players moved, besides where the
players stand: each recomputing layer's inputs on a tracked frame that do not move with a player,
read once per tracked frame off the real frame, so a port (`trackviz.viewer.ports`) reads them as
its layer reads its context.

A frame as a port reads it, `inputs` with the players where they stand:

    frame_id, period, clock_s  the tracked frame
    length, width              the pitch, in metres
    ids, side, keeper          the players in the page's order (home, then away, by shirt
                               number): player_id, "home" or "away", and whether the sheet has
                               him in goal
    rows                       the slots in the order of the frame's rows in the cache, the order
                               a layer meets the players in, which a tie or a running product reads
    home_attacks               1 where the home team attacks towards +x in this period, else -1
    xy                         (n, 2) where each player stands, in metres
    v, vc                      (n, 2) the centred and the causal velocity in m/s, NaN where the
                               cache has none (`trackviz.pitch_control.velocities` reads both)
    ball                       (3,) the tracking's ball, not the flight the page draws
    possession                 the side in possession in the phase under way
                               (`Scene.in_possession`), None out of play
    phase                      that phase's {"in": side in possession, "out": the other side's
                               phase type}, None out of play
    carrier                    the slot of the player possession's player under way
                               (`events.carrier`), None between possessions or off the frame
    held                       that possession's {"side", "organised", "structure", "attacks"}:
                               its team, organised_defense, defensive_structure and attacking_side
                               as +1 towards +x, None between possessions (`possession.held`)
    options                    the passing options live at the frame (`passing_options.live`),
                               each [player slot, carrier slot, frame_start, frame_end], in the
                               events' order
    extra                      each port's own inputs by layer name
                               (`trackviz.viewer.ports.inputs`)

Every number is the cache's own, a float32 read as a double, and the page holds them to the bit. A
moved player keeps the velocity he had and stands where `trackviz.whatif.move` writes him, in the
cache's float32, so only `xy` changes from the real frame to a moved one. NaN stands for a missing
number and None for a missing choice.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .. import events, possession
from ..events import sign
from ..layers import Context
from ..passing_options import live


def inputs(ctx: Context, order: Sequence[int]) -> dict:
    """The frame `ctx` as a port reads it, its players in `order`, the page's slots, each where
    he stands on `ctx`: the module's table. Read it off the real frame and give it the moved
    positions (`positions`), as the page does."""
    from . import ports
    m, f, p = ctx.match, ctx.frame, ctx.players
    slot = {int(pid): k for k, pid in enumerate(order)}
    by_id = p.set_index("player_id").loc[list(order)]
    keepers = set(m.roster["player_id"][m.roster["position"] == "GK"].astype(int))
    side_of = {int(t): s for s, t in m.team_ids.items()}
    period = int(f["period"])
    return {"frame_id": int(f["frame_id"]), "period": period, "clock_s": float(f["clock_s"]),
            "length": float(m.pitch_length), "width": float(m.pitch_width),
            "ids": [int(i) for i in order], "side": by_id["team"].astype(str).tolist(),
            "keeper": [int(i) in keepers for i in order],
            "rows": [slot[int(i)] for i in p["player_id"]],
            "home_attacks": 1 if m.play_direction[period - 1] == "left_to_right" else -1,
            "xy": positions(ctx, order),
            "v": _pairs(by_id, "vx", "vy"), "vc": _pairs(by_id, "vx_causal", "vy_causal"),
            "ball": [_number(f.get(c)) for c in ("ball_x", "ball_y", "ball_z")],
            "possession": _possession(ctx, side_of), "phase": _phase(ctx, side_of),
            "carrier": _slot(events.carrier(ctx.events), slot),
            "held": _held(ctx, side_of),
            "options": [[slot[int(o.player_id)], slot[int(o.player_in_possession_id)],
                         int(o.frame_start), int(o.frame_end)]
                        for o in live(ctx).itertuples(index=False)],
            "extra": ports.inputs(ctx, order)}


PER_FRAME = ("clock_s", "home_attacks", "possession", "phase", "carrier", "held", "options",
             "extra")


def window(contexts: Sequence[Context], order: Sequence[int]
           ) -> tuple[dict[str, np.ndarray], list[dict]]:
    """What a window of the page carries of `inputs` over its tracked frames `contexts`, its
    players in `order`: the velocities and the ball as float32 arrays, to the bit (in_v and in_vc
    (T, n, 2), in_ball (T, 3)), the cache's row order (in_rows (T, n)), and PER_FRAME as an entry
    per frame, a NaN in it written "NaN", which JSON has no word for. The rest the page has
    already: the positions in the window's xy, the players in its index, the pitch and the frame
    from its meta."""
    tables = [inputs(c, order) for c in contexts]
    arrays = {"in_v": np.array([t["v"] for t in tables], np.float32).reshape(-1, len(order), 2),
              "in_vc": np.array([t["vc"] for t in tables], np.float32).reshape(-1, len(order), 2),
              "in_ball": np.array([t["ball"] for t in tables], np.float32).reshape(-1, 3),
              "in_rows": np.array([t["rows"] for t in tables], np.uint8).reshape(-1, len(order))}
    return arrays, [_written({k: t[k] for k in PER_FRAME}) for t in tables]


def _written(v: object) -> object:
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, dict):
        return {k: _written(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_written(x) for x in v]
    return v


def positions(ctx: Context, order: Sequence[int]) -> list[list[float]]:
    """Where each player of `order` stands on `ctx`, in metres."""
    xy = ctx.players.set_index("player_id").loc[list(order), ["x", "y"]].to_numpy(float)
    return xy.tolist()


def _pairs(p: pd.DataFrame, a: str, b: str) -> list[list[float]]:
    if not {a, b} <= set(p.columns):
        return [[float("nan")] * 2 for _ in range(len(p))]
    return p[[a, b]].to_numpy(float).tolist()


def _number(v: object) -> float:
    return float("nan") if v is None or pd.isna(v) else float(v)


def _slot(pid: int | None, slot: dict[int, int]) -> int | None:
    return None if pid is None else slot.get(int(pid))


def _possession(ctx: Context, side_of: dict[int, str]) -> str | None:
    team = ctx.scene.in_possession(int(ctx.frame["frame_id"])) if ctx.scene is not None else None
    return None if team is None else side_of[team]


def _phase(ctx: Context, side_of: dict[int, str]) -> dict | None:
    if ctx.scene is None:
        return None
    rows, f = ctx.scene.phase_rows, int(ctx.frame["frame_id"])
    if f >= len(rows) or rows[f] < 0:
        return None
    row = ctx.scene.phases.iloc[rows[f]]
    return {"in": side_of[int(row["team_in_possession_id"])],
            "out": str(row["team_out_of_possession_phase_type"])}


def _held(ctx: Context, side_of: dict[int, str]) -> dict | None:
    pp = possession.held(ctx)
    if pp is None:
        return None
    organised = pp.get("organised_defense")
    return {"side": side_of[int(pp["team_id"])],
            "organised": None if pd.isna(organised) else bool(organised),
            "structure": _number(pp.get("defensive_structure")),
            "attacks": int(sign(pd.Series([pp["attacking_side"]]))[0])}
