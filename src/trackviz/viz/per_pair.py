"""The PerPair renderer: any layer's value per ordered pair of players, drawn as a lane on the pitch
from the first player to the second, as the 3D viewer draws a passing option (page.html, setLane),
so a figure and the viewer read one way.

A lane starts START_M out from the first player, or half way to the second for a pair closer than
twice that, START_SHARE of its width there, and widens to its full width at the second, so it
points the way the pair reads: WIDTH_M[0] metres at a value of 0, WIDTH_M[1] at 1. It is filled in
the role's colour at an opacity from ALPHA[0] to ALPHA[0] + ALPHA[1] as the optional strength runs
from 0 to 1, the floor where a pair's strength is missing and the top when the output has none,
over the pitch's lines and under the tokens, whose discs cover its ends. Where the role's colour
at the top does not hold 3:1 on what the lanes sit on, each lane is cased CASE_M wide round the
outside in the ink that does, at its own opacity, so a weak lane stays faint, and never in a muted
theme (`Theme.case`, `furniture.band`); the keys are cased the same on the stage. An optional
edge, a role or two joined by "|", draws the lane's sides and far end EDGE_PT points wide, one role
each side when there are two, meeting at the end's middle, inside the lane. The values a layer
offers per pair, its output's table, go off the pitch, so the pitch keeps only the lanes: a table
in the panel beside it (`panel`), a row per pair keyed by the second player's token as the pitch
draws it, whose columns, rows, order and bold cells are each a keyword. Asked (`draw`'s `tags`),
a lane with an edge has its words by its second player, in its edge's colour, for a reader the
colour alone does not tell which edge it is, or any pair's do: a tag as far out as a PerPlayer
word, over him where that spot is free, else on the first side that keeps inside the pitch's box
and off every player and every other word, crossing as little of the lanes as it can
(`trackviz.viz.furniture.tags`), the edged lanes' words first, then the widest. Dashed means not
real: an estimated or a moved output's lanes are outlined in the theme's dashes, and their edges
dashed.

    c = canvas.scene_canvas(scene, frame, title, legend="side")
    (out,) = layers.run(layers.get("passing_options"), ctx)
    per_pair.draw(c.ax, out, ctx, c.theme)
    per_pair.panel(c.legend, out, c.ax, ctx, players.player_colours(ctx, kits), "By receiver",
                   columns=["xT", "xC"], sort="xC")
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import style
from ..layers import Context, PerPair
from . import furniture
from .furniture import Legend
from .per_player import CASE_M, LABEL_GAP_M, RING_W_M, cell, listing, offered, radius
from .pitch import points_per_metre
from .players import NUMBER_SHARE, RING_M, TOKEN_M
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# the viewer's lane (page.html, LANE_M and setLane): its width at the weakest and the strongest
# value, where it starts out from the first player and the share of its width there, and the floor
# and range of its opacity
WIDTH_M, START_M, START_SHARE, ALPHA = (0.06, 1.0), 0.6, 0.3, (0.22, 0.5)
EDGE_PT = 1.2                          # set by eye: the viewer's 1.5 px edge, at a figure's scale
LANE_Z, EDGE_Z, LABEL_Z = 4.2, 4.3, 7.5   # over the pitch's and the marks' lines, under the tokens
_REAL = ("measured", "provider model", "derived")


def width(value: float | np.ndarray) -> float | np.ndarray:
    """A lane's width at its far end, in metres, for values in [0, 1]."""
    return WIDTH_M[0] + (WIDTH_M[1] - WIDTH_M[0]) * np.clip(value, 0.0, 1.0)


def outline(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """(4, 2) the lane from `a` to `b`, `w` metres wide at `b`: its start's left corner, its end's
    left and right, its start's right, left looking from `a` to `b`. A pair closer than twice
    START_M starts half way, so the lane keeps an area: started past the second player it would
    be a line, and a casing's mitred corners round a line run across the pitch."""
    d = b - a
    length = float(np.hypot(*d))
    u = d / length if length > 0 else np.array([1.0, 0.0])
    n = np.array([-u[1], u[0]])
    start = a + u * min(START_M, length / 2)
    w1 = w / 2
    w0 = START_SHARE * w1
    return np.array([start + n * w0, b + n * w1, b - n * w1, start - n * w0])


def _on(pairs: PerPair, ctx: Context) -> pd.DataFrame:
    """The pairs whose two players are on the context's frame and that have a value."""
    on = set(ctx.players["player_id"])
    df = pairs.pairs
    return df[df["from_id"].isin(on) & df["to_id"].isin(on) & df["value"].notna()]


def words(pairs: PerPair, columns: bool | Sequence[str] = True) -> pd.Series:
    """Each pair's words, indexed as `pairs.pairs`: its label where it has one, else its table's
    `columns` (as `panel` takes them), a number as "name value" and a word as it is, joined by
    " · "."""
    names = offered(pairs.table, columns)

    def one(row: dict) -> str:
        if isinstance(row.get("label"), str) and row["label"]:
            return row["label"]
        cells = [(c, cell(row[c], pairs.table[c])) for c in names]
        return " · ".join(f"{c} {v}" if pairs.table[c] else v for c, v in cells if v)

    return pd.Series([one(r) for r in pairs.pairs.to_dict("records")], index=pairs.pairs.index,
                     dtype=object)


def draw(ax: Axes, pairs: PerPair, ctx: Context, theme: Theme | None = None,
         tags: bool | str | Collection[int] = False,
         columns: bool | Sequence[str] = True, surface: str = "stage") -> list:
    """Every pair of `pairs` whose two players are on the context's frame, as a lane in metres;
    a pair with no value is left out. `tags` puts pairs' words (`words`, of their `columns`) as
    tags by their second players: False, the default, none, since the legend keys each edge and
    a word on the pitch repeats it; "edged" those of the lanes with an edge, each in its edge's
    colour, for a reader an edge's colour alone does not tell which it is (WCAG 2.1, SC 1.4.1);
    True every pair's, a set of second players' ids those pairs'. `surface` is what the lanes sit
    on, the stage or the turf. Returns the artists, so a video frame can replace them."""
    from matplotlib.patches import PathPatch, Polygon
    t = current(theme)
    colour = t.colour(pairs.style)
    bg = t.palette.surfaces[surface]
    case = t.case(style.over(colour, ALPHA[0] + ALPHA[1], bg), bg)
    real = (pairs.provenance or "measured") in _REAL
    at = ctx.players.set_index("player_id")[["x", "y"]]
    df = _on(pairs, ctx)
    top = "strength" not in df
    said = words(pairs, columns) if tags is not False else None
    arts, lanes, notes = [], [], []
    for i, row in zip(df.index, df.to_dict("records")):
        a, b = (at.loc[row[k]].to_numpy(float) for k in ("from_id", "to_id"))
        lanes.append((a, b))
        xy = outline(a, b, float(width(row["value"])))
        s = 1.0 if top else row["strength"]
        alpha = ALPHA[0] + ALPHA[1] * (0.0 if pd.isna(s) else float(np.clip(s, 0.0, 1.0)))
        lane = ax.add_patch(Polygon(xy, closed=True, facecolor=colour, alpha=alpha,
                                    edgecolor="none", zorder=LANE_Z))
        arts.append(lane)
        ring = furniture.band(xy, CASE_M) if case else None
        if ring is not None:
            arts.append(ax.add_patch(PathPatch(ring, facecolor=case, alpha=alpha,
                                               edgecolor="none", zorder=LANE_Z)))
        if not real:
            arts.append(ax.add_patch(Polygon(xy, closed=True, fill=False, edgecolor=colour,
                                             lw=EDGE_PT, linestyle=t.linestyle("estimated"),
                                             zorder=EDGE_Z, clip_path=lane, clip_box=ax.bbox)))
        edge = row.get("edge")
        edged = isinstance(edge, str) and bool(edge)
        if edged:
            arts += _edges(ax, xy, edge.split("|"), t, real, lane)
        asked = (edged if tags == "edged" else tags is True
                 or (not isinstance(tags, (bool, str)) and row["to_id"] in tags))
        if said is not None and asked and said[i]:
            shade = t.colour(edge) if edged and "|" not in edge else colour
            notes.append((not edged, -float(row["value"]), len(notes), b, said[i], shade))
    if notes:
        notes.sort(key=lambda n: n[:3])
        clear = radius(ax, True) + RING_W_M / 2 + CASE_M + LABEL_GAP_M
        arts += furniture.tags(ax, np.array([n[3] for n in notes]), [n[4] for n in notes],
                               [n[5] for n in notes], t, NUMBER_SHARE * TOKEN_M, clear,
                               at.to_numpy(float), TOKEN_M / 2 + RING_M, lanes, LABEL_Z)
    return arts


def _edges(ax: Axes, xy: np.ndarray, roles: list[str], t: Theme, real: bool,
           lane: object) -> list:
    """The lane's sides and far end in one role, or the left side and half the end in the first
    and the right in the second, clipped to the lane so an edge is never wider than its lane, as
    the viewer draws it inside the lane's own surface, and to the axes' box, which a clip path of
    its own would replace, so a lane that leaves a window of the pitch takes its edges with it."""
    middle = (xy[1] + xy[2]) / 2
    runs = ([(xy, roles[0])] if len(roles) == 1 else
            [(np.array([xy[0], xy[1], middle]), roles[0]),
             (np.array([xy[3], xy[2], middle]), roles[1])])
    style_ = t.linestyle("measured" if real else "estimated")
    return [ax.plot(*p.T, color=t.colour(role), lw=EDGE_PT, linestyle=style_,
                    solid_joinstyle="miter", solid_capstyle="butt", zorder=EDGE_Z,
                    clip_path=lane, clip_box=ax.bbox)[0] for p, role in runs]


def edges(pairs: PerPair, ctx: Context) -> dict[str, str]:
    """What the keys say each edge on the frame means: an edged lane's label, words to its role
    or two joined by "|"."""
    df = _on(pairs, ctx)
    found: dict[str, str] = {}
    if {"edge", "label"} <= set(df.columns):
        for edge, label in zip(df["edge"], df["label"]):
            if isinstance(edge, str) and edge and isinstance(label, str) and label:
                found.setdefault(label, edge)
    return found


def panel(legend: Legend, pairs: PerPair, ax: Axes, ctx: Context, colours: pd.DataFrame,
          what: str, columns: bool | Sequence[str] = True, rows: bool | Collection[int] = True,
          sort: str | None = None, ascending: bool = False,
          bold: bool | Collection[int] = True, keys: bool = True,
          theme: Theme | None = None, edged: Mapping[str, str] | None = None) -> None:
    """The output's table off the pitch, so the pitch keeps only the lanes: under a heading
    `what`, the lanes' keys, then a row per pair on the frame, keyed by its second player's token
    as `ax` draws it in the shirt and number colours of `colours`
    (`trackviz.viz.players.player_colours`), its cells under their columns' names. The keys say
    what a lane's width and its edges are, as every mark that carries a value is labelled: the
    layer's width samples (`PerPair.key`) and an edged lane's label for each edge, `edged`, words
    to a role, or those on the frame when None (`edges`); `keys` False leaves them out, and
    `theme` is the one the layer is drawn in, the legend's when None. Each other keyword takes
    the general form or the specific: `columns` True, every column the layer offers, in its
    order, or the names to list, in yours; `rows` True, every pair, or a set of second players'
    ids; `sort` the column the rows go by, the lane's value when None, highest first unless
    `ascending`; `bold` True, the highest value of each numeric column, False, none, or the rows
    of a set of second players' ids (`trackviz.viz.per_player.listing`)."""
    df = _on(pairs, ctx)
    found = (edges(pairs, ctx) if edged is None else dict(edged)) if keys else {}
    keyed = keys and bool(pairs.key or found)
    if keyed:
        key(legend, pairs, ax, what, dict(pairs.key), found, theme or legend.theme)
    listing(legend, df, "to_id", pairs.table, ax, ctx, colours, what, columns, rows, sort,
            ascending, bold, not keyed)


def key(legend: Legend, pairs: PerPair, ax: Axes, what: str,
        samples: Mapping[str, float] | None = None, edges: Mapping[str, str] | None = None,
        theme: Theme | None = None) -> None:
    """The lanes' keys under a heading `what`: one lane for each of `samples`, words to a value,
    as wide against its key as it is on the pitch of `ax`; and one for each of `edges`, words to a
    role or two joined by "|", at the widest sample's width, edged as on the pitch."""
    t = current(theme)
    legend.heading(what)
    per_m = points_per_metre(ax)
    colour = t.colour(pairs.style)
    alpha = ALPHA[0] + ALPHA[1]
    stage = legend.theme.palette.stage
    cased = {"case": t.case(style.over(colour, alpha, stage), stage), "case_pt": CASE_M * per_m}
    for words, value in (samples or {}).items():
        legend.lane(colour, words, float(width(value)) * per_m, START_SHARE, alpha, **cased)
    widest = max((samples or {0: 1.0}).values())
    for words, roles in (edges or {}).items():
        legend.lane(colour, words, float(width(widest)) * per_m, START_SHARE, alpha,
                    [t.colour(r) for r in roles.split("|")], EDGE_PT, **cased)
