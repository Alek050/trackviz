"""Who is drawn: any layer's outputs kept to the players a figure's user picks, every player, one
team, one player or several, by output type alone, so a plugin's layer takes the choice as the
package's do.

A ring or a word goes by its player and a path by its player. A lane goes by its ends: drawn where
either is chosen, or only where the end `ends` names is, "from" its first player, the one who acts
(the marker, the presser, the passer), or "to" its second. A mark goes by its team, and one with
no team, a line across the pitch say, is drawn whoever is chosen. A field is the model's, no one
player's, and a value per frame the frame's, so both stay; so does a layer that declares itself
`whole` (`trackviz.layers.Layer`), Law 11's line and the positions it sets.

The model has run on all 22 players: the choice hides what the others draw and changes nothing of
what it keeps, so a number's ring keeps its share of the largest on the frame, chosen or not.

    keep(out, ctx, "home")                  # one team
    keep(out, ctx, {player_id}, "from")     # one player, and only the lanes he starts
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace

import numpy as np
import pandas as pd

from ..io import Match
from ..layers import Context, Marks, Output, Paths, PerPair, PerPlayer

Who = bool | str | Collection[int]
TEAMS = ("home", "away")
ENDS = ("both", "from", "to")
DRAWN_FOR = "Drawn for"
LANES = {"from": "Lanes from them", "to": "Lanes to them"}


def check(match: Match, who: Who, ends: str = "both") -> None:
    """Refuse a choice the figure cannot read: `who` True (every player), False (none), "home" or
    "away", or a collection of the match's players' ids, never the tracking's `trackable_object`,
    which names no one here, nor a lone id or an iterator, which the figure would read once and
    find empty after; `ends` one of ENDS."""
    if ends not in ENDS:
        raise ValueError(f"ends is {', '.join(map(repr, ENDS))}, not {ends!r}")
    if isinstance(who, bool):
        return
    if isinstance(who, str):
        if who not in TEAMS:
            raise ValueError(f"who is True, False, 'home', 'away' or a set of player ids, not "
                             f"{who!r}")
        return
    if not isinstance(who, Collection):
        raise TypeError(f"who is True, False, 'home', 'away' or a collection of player ids, such "
                        f"as a set, not {type(who).__name__}")
    ids = list(who)
    if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in ids):
        raise TypeError(f"who's ids are the players' integer ids, not {ids!r}")
    unknown = sorted(set(map(int, ids)) - set(match.roster["player_id"].astype(int)))
    if unknown:
        raise ValueError(f"who names no player of match {match.match_id}: "
                         f"{', '.join(map(str, unknown))}")


def players(ctx: Context, who: Who) -> frozenset[int] | None:
    """The ids `who` picks on the context's frame: None for every player (True), none (False),
    a team's on the frame, or the ids given."""
    if who is True:
        return None
    if who is False:
        return frozenset()
    if isinstance(who, str):
        p = ctx.players
        return frozenset(p.loc[p["team"] == who, "player_id"].astype(int))
    return frozenset(int(i) for i in who)


def keep(o: Output, ctx: Context, who: Who, ends: str = "both") -> Output:
    """The output with only what `who` picks on the context's frame, by its type; a field, a
    value per frame and anything on a choice of every player come back as they are."""
    ids = players(ctx, who)
    if ids is None:
        return o
    if isinstance(o, PerPlayer):
        return replace(o, values=o.values[o.values.index.isin(ids)], vmax=_top(o, ctx))
    if isinstance(o, PerPair):
        f, t = o.pairs["from_id"].isin(ids), o.pairs["to_id"].isin(ids)
        return replace(o, pairs=o.pairs[{"both": f | t, "from": f, "to": t}[ends]])
    if isinstance(o, Paths):
        return replace(o, points=o.points[o.points["player_id"].isin(ids)])
    if isinstance(o, Marks):
        teams = {who} if isinstance(who, str) else set(
            ctx.players.loc[ctx.players["player_id"].isin(ids), "team"])
        return replace(o, marks=tuple(m for m in o.marks if m.team is None or m.team in teams))
    return o


def _top(o: PerPlayer, ctx: Context) -> float | None:
    """A number's top as the frame draws it unchosen: its own `vmax`, else the largest of the
    players on the frame (`trackviz.viz.per_player.widths`); None for a boolean or a word, or a
    largest of 0 or below, which draws no ring either way."""
    v = o.values
    if o.vmax is not None or pd.api.types.is_bool_dtype(v.dtype) \
            or not pd.api.types.is_numeric_dtype(v.dtype):
        return o.vmax
    on = v[v.index.isin(set(ctx.players["player_id"])) & v.notna()].to_numpy(float)
    top = float(on.max(initial=0.0))
    return top if top > 0 else None


def words(match: Match, who: Who, ends: str = "both") -> list[tuple[str, str]]:
    """The choice as the legend says it, (words, value) lines: the team's name, or each chosen
    player's number and name by team and number, "No player" for none, and which lanes `ends`
    keeps; no line for every player."""
    if who is True:
        return []
    if who is False:
        lines = [("No player", "")]
    elif isinstance(who, str):
        lines = [(match.sheet.get(f"{who}_team", {}).get("short_name", who), "")]
    else:
        r = match.roster.assign(player_id=match.roster["player_id"].astype(int))
        r = r[r["player_id"].isin({int(i) for i in who})].sort_values("jersey_number",
                                                                     kind="stable")
        if "team" in r:
            r = r.sort_values("team", key=lambda s: s.map(TEAMS.index), kind="stable")
        lines = [(f"{int(n)} {s}", "")
                 for n, s in zip(r["jersey_number"], r["short_name"])] or [("No player", "")]
    return lines + ([(LANES[ends], "")] if ends in LANES else [])
