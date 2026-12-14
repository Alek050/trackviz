"""The players and the ball, which every 2D layer sits on.

A player is a token in the shirt's colour with the number in the number's, as the match sheet gives
them; a goalkeeper in the colours chosen for the match. Tokens are drawn in metres, so a figure, a
video frame and any size of either show them the same: TOKEN_M across, a 290 pt² node on a box
6.77 in tall for 74 m of pitch, the scale of the figures this standard grew from. A token whose
shirt holds under 3:1 on the pitch is outlined in the ink that reads (`trackviz.style.casing`),
the rest in a hairline of the stage so two tokens that touch stay two, and each number is drawn
with its token, so a token over another hides that one's number with it. The player on the ball
carries a ring: the player of the provider's player possession under way, first touch to last,
as the 3D viewer's offside layer reads it; the tracking's own carrier names the other side
mid-move around a contested ball (docs/research/checks/carrier_sources.py). A player who has been
moved (`Context.moved`) is not real, so his token's edge is dashed: the theme's dashes in the ink
over the stage's colour, which reads on any shirt in either mode.

The ball is a Telstar, BALL_M in radius. Its height shows as its shadow, cast on the turf by a
light at 45 degrees, so the shadow lies as far from the ball as the ball is high; asked for
(`height=True`), the height is written above HIGH_M, SkillCorner's threshold for a high pass
(specification p. 43).
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import events, style
from ..kitcolours import Kit
from ..layers import Context
from . import furniture
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# a 17 pt node (`trackviz.style.TOKEN_M`) with its number at 7.5 pt; the carrier's ring, out from
# the token, and its line, set by eye
TOKEN_M = style.TOKEN_M
NUMBER_SHARE, RING_M, RING_PT = 0.44, 0.45, 1.6
BALL_M, HIGH_M = 0.65, 1.8
HALO_PT = 2.4           # a word's halo on the pitch, set by eye
# a moved token's dashed edge, as heavy as the carrier's ring, and the stage's under it, by eye
MOVED_PT, MOVED_UNDER_PT = RING_PT, RING_PT + 1.0


def player_colours(ctx: Context, kits: Mapping[str, Kit]) -> pd.DataFrame:
    """Per player on the frame: player_id, shirt and number colours, from `kits`
    (`trackviz.kitcolours.match_kits`), a goalkeeper in the team's keeper kit. A goalkeeper is the
    sheet's role GK; a substitute's role is SUB, so a keeper who comes on reads as outfield."""
    roster = ctx.match.roster.set_index("player_id")
    p = ctx.players[["player_id", "team"]].copy()
    keeper = roster["position"].reindex(p["player_id"]).eq("GK").to_numpy()
    worn = [kits[f"{t} keeper" if k else t] for t, k in zip(p["team"], keeper)]
    p["shirt"], p["number"] = [k.shirt for k in worn], [k.number for k in worn]
    return p


def word(p: style.Palette, surface: str = "stage") -> tuple[str, str]:
    """A word on the pitch's ink and the colour it is haloed in, since a wide halo is the word's
    background (WCAG 2.1, SC 1.4.3, 4.5:1): the mode's ink on what it sits on, and on the turf the
    ink of INKS and the stripe that read best together, the light grey on the dark stripe in
    either mode, since the light mode's near-black holds 3.88:1 at most on the turf."""
    if surface not in ("turf", "turf_dark"):
        return p.ink, p.surfaces[surface]
    return max(((i, s) for i in style.INKS for s in (p.turf, p.turf_dark)),
               key=lambda pair: style.contrast(*pair))


def on_the_ball(ctx: Context) -> int | None:
    """The player of the player possession under way at the frame (`trackviz.events.carrier`)."""
    return events.carrier(ctx.events)


def draw_players(ax: Axes, ctx: Context, colours: pd.DataFrame, theme: Theme | None = None,
                 surface: str = "stage", numbers: bool = True,
                 names: bool | Collection[int] = False) -> list:
    """Every player of the frame as a token, the carrier ringed, a moved player's edge dashed,
    and with `names` (True, or the ids of the players to name) the sheet's short name under each,
    haloed in the surface's colour so it reads across the pitch's lines.
    `colours` is `player_colours`'s table; `surface` is what the tokens sit on, the stage or the
    turf. Returns the artists, so a video frame can replace them."""
    from matplotlib import patheffects
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.transforms import Affine2D
    t = current(theme)
    bg = t.palette.surfaces[surface]
    shirts = colours.set_index("player_id")
    roster = ctx.match.roster.set_index("player_id")
    ink, under = word(t.palette, surface)
    haloed = [patheffects.withStroke(linewidth=HALO_PT, foreground=under)]
    label = t.font("label")
    face = (tuple(label["family"]), label["weight"])
    arts = []
    carrier = on_the_ball(ctx)
    # each player a step up within [6, 6.5), his number just over his token, so a token drawn
    # over another hides that one's number too; names (7) and tags (7.5) stay over all of them
    step = 0.5 / max(len(ctx.players), 1)
    for k, row in enumerate(ctx.players.itertuples(index=False)):
        shirt, number = shirts.loc[row.player_id, ["shirt", "number"]]
        edge = style.casing(shirt, bg) or t.palette.stage
        arts.append(ax.add_patch(Circle((row.x, row.y), TOKEN_M / 2, facecolor=shirt,
                                        edgecolor=edge, lw=1.0, zorder=6 + k * step)))
        if row.player_id in ctx.moved:
            for colour, lw, dashes, z in ((bg, MOVED_UNDER_PT, "solid", 0.1),
                                          (t.palette.ink, MOVED_PT, t.linestyle("moved"), 0.2)):
                arts.append(ax.add_patch(Circle((row.x, row.y), TOKEN_M / 2, fill=False,
                                                edgecolor=colour, lw=lw, linestyle=dashes,
                                                zorder=6 + (k + z) * step)))
        if numbers:
            path = furniture.centred(str(int(roster.at[row.player_id, "jersey_number"])), face)
            arts.append(ax.add_patch(PathPatch(path, facecolor=number, edgecolor="none",
                                               zorder=6 + (k + 0.5) * step,
                                               transform=Affine2D().scale(
                                                   NUMBER_SHARE * TOKEN_M).translate(row.x, row.y)
                                               + ax.transData)))
        if names is True or (names and row.player_id in names):
            arts.append(ax.text(row.x, row.y - TOKEN_M / 2 - RING_M,
                                roster.at[row.player_id, "short_name"],
                                ha="center", va="top", zorder=7, path_effects=haloed, clip_on=True,
                                **t.font("caption") | {"color": ink}))
        if row.player_id == carrier:
            arts.append(ax.add_patch(Circle((row.x, row.y), TOKEN_M / 2 + RING_M, fill=False,
                                            edgecolor=t.palette.ink, lw=RING_PT, zorder=5)))
    return arts


def draw_ball(ax: Axes, ctx: Context, theme: Theme | None = None,
              surface: str = "stage", height: bool = False) -> list:
    """The ball at its tracked spot, its shadow cast at 45 degrees, and with `height` its height
    written above HIGH_M, inked and haloed as the players' names are on `surface` (`word`).
    Nothing on a frame where the ball has no position."""
    from matplotlib import patheffects
    from matplotlib.patches import Circle
    t = current(theme)
    x, y, z = (ctx.frame.get(c) for c in ("ball_x", "ball_y", "ball_z"))
    if pd.isna(x) or pd.isna(y):
        return []
    z = 0.0 if pd.isna(z) else float(z)
    arts = [ax.add_patch(Circle((x + z / np.sqrt(2), y - z / np.sqrt(2)), BALL_M, lw=0,
                                facecolor=style.INKS[1], alpha=0.45, zorder=4.5))]
    arts += furniture.telstar(ax, x, y, BALL_M, zorder=8)
    if height and z > HIGH_M:
        ink, under = word(t.palette, surface)
        arts.append(ax.text(x, y + 2 * BALL_M, f"{z:.1f} m", ha="center", va="bottom",
                            zorder=8.5, clip_on=True, path_effects=[patheffects.withStroke(
                                linewidth=HALO_PT, foreground=under)],
                            **t.font("caption") | {"color": ink}))
    return arts
