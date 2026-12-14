"""The PerPlayer renderer: any layer's value per player, drawn on the player. A boolean value is a
ring around each player it holds for; a number is a ring widening with its share of the largest on
the frame, its figures off the pitch; any other value is a word over the player.

A ring is RING_W_M wide and sits where the carrier's ring does (`trackviz.viz.players`), centred on
the token TOKEN_M / 2 + RING_M out; on the carrier himself, who wears that ring, it goes round it,
GAP_M clear of its line. A number's ring keeps that inner edge and grows outwards, from VALUE_W_M[0]
wide just above 0 to VALUE_W_M[1] at the largest, with no ring at 0 or below. A ring is drawn in the
role's colour and, where that holds under 3:1 on its surface (`Theme.case`), between two edges of
the ink that does, CASE_M each; it is cut into the theme's dashes when the output is estimated or
moved, since dashed means not real. A word is a tag as the viewer's (`trackviz.viz.furniture.tag`),
its letters as high as the shirt numbers, LABEL_GAP_M out from the ring a carrier's value would
take, so it reads on any surface: over the player where that spot is free, else on the first side
that keeps inside the pitch's box and off every player and every other word
(`trackviz.viz.furniture.tags`), the largest values first; `trackviz.viz.canvas.figure` draws
words only when asked, so its pitch keeps the marks alone. Everything but the carrier's ring,
whose line is set in points, is in metres, so a figure and a video frame of any size show it the
same.

The values a layer offers per player, its output's table, go off the pitch: a table in the panel
beside it (`panel`), a row per player keyed by his token as the pitch draws it, whose columns,
rows, order and bold cells are each a keyword. `listing` is that table for any output that keys
its rows by a player, a pair's second player included (`trackviz.viz.per_pair.panel`).

    for out in layers.run(layers.get("offside"), ctx):
        if isinstance(out, layers.PerPlayer):
            per_player.draw(c.ax, out, ctx, c.theme)
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..layers import Context, PerPlayer
from .furniture import Legend, tags
from .pitch import points_per_metre
from .players import NUMBER_SHARE, RING_M, RING_PT, TOKEN_M, on_the_ball
from .theme import Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# set by eye: a ring as wide as a line of the Marks renderer, its ink edges, its gap to the
# carrier's ring, and a word's gap over the outer ring
RING_W_M, CASE_M, GAP_M, LABEL_GAP_M = 0.30, 0.10, 0.25, 0.30
# set by eye: a number's ring just above 0 and at the largest, the lane's thinnest at one end
VALUE_W_M = (0.06, 0.45)
RING_Z, LABEL_Z = 5.2, 7.5          # round the tokens (6), by the carrier's ring (5); words on top
_REAL = ("measured", "provider model", "derived")


def radius(ax: Axes, carrier: bool) -> float:
    """The middle of a ring's line, in metres from the token's centre: the carrier's ring's own, or
    round it on the carrier, whose ring's line is RING_PT points wide on `ax`."""
    if not carrier:
        return TOKEN_M / 2 + RING_M
    half = RING_PT / 2 / points_per_metre(ax)
    return TOKEN_M / 2 + RING_M + half + GAP_M + CASE_M + RING_W_M / 2


def widths(values: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """A number's ring width in metres, from VALUE_W_M[0] just above 0 to VALUE_W_M[1] at `vmax`,
    the largest value when None; 0, no ring, at 0 or below."""
    v = np.asarray(values, float)
    top = v.max(initial=0.0) if vmax is None else vmax
    share = np.clip(v / top, 0.0, 1.0) if top > 0 else np.zeros_like(v)
    return np.where(v > 0, VALUE_W_M[0] + (VALUE_W_M[1] - VALUE_W_M[0]) * share, 0.0)


def _on(values: PerPlayer, ctx: Context) -> pd.Series:
    """The values of the players on the context's frame that have one."""
    v = values.values
    return v[v.index.isin(set(ctx.players["player_id"])) & v.notna()]


def worded(values: PerPlayer) -> bool:
    """Whether the output is drawn as words over its players: neither booleans nor numbers."""
    kind = values.values.dtype
    return not (pd.api.types.is_bool_dtype(kind) or pd.api.types.is_numeric_dtype(kind))


def draw(ax: Axes, values: PerPlayer, ctx: Context, theme: Theme | None = None,
         surface: str = "stage", vmax: float | None = None) -> list:
    """The value of each player on the context's frame: a ring where a boolean value is True, a
    ring widening with a number's share of `vmax`, the output's own (`PerPlayer.vmax`) when None
    and the largest on the frame when that is None too (`widths`), else the value as a word over
    the player; a player not on the frame, or a missing value, is left out. `surface` is what the
    players stand on, the stage or the turf. Returns the artists, so a video frame can replace
    them."""
    if values.style == "kit":
        raise ValueError("a value per player is drawn in a role's colour, not in the kits")
    t = current(theme)
    colour, bg = t.colour(values.style), t.palette.surfaces[surface]
    at = ctx.players.set_index("player_id")[["x", "y"]]
    v = _on(values, ctx)
    dashed = (values.provenance or "measured") not in _REAL
    if pd.api.types.is_bool_dtype(v.dtype):
        on = v.index[v.to_numpy(bool)]
        return _rings(ax, at.loc[on], np.full(len(on), RING_W_M), colour, bg, dashed, ctx, t)
    if pd.api.types.is_numeric_dtype(v.dtype):
        w = widths(v.to_numpy(float), values.vmax if vmax is None else vmax)
        return _rings(ax, at.loc[v.index[w > 0]], w[w > 0], colour, bg, dashed, ctx, t)
    return _words(ax, at.loc[v.index], v, colour, ctx, t)


def _rings(ax: Axes, at: pd.DataFrame, width: np.ndarray, colour: str, bg: str, dashed: bool,
           ctx: Context, t: Theme) -> list:
    """A ring round each player of `at`, `width` metres wide, its inner edge where a RING_W_M
    ring's is, so a wider one grows outwards."""
    from matplotlib.patches import Circle
    per_m = points_per_metre(ax)
    case = t.case(colour, bg)
    prov, carrier = ("estimated" if dashed else "measured"), on_the_ball(ctx)
    arts = []
    for pid, (x, y), w in zip(at.index, at.to_numpy(float), width):
        r = radius(ax, pid == carrier) + (w - RING_W_M) / 2
        line = w * per_m
        edged = line + 2 * CASE_M * per_m
        if case:
            arts.append(ax.add_patch(Circle((x, y), r, fill=False, edgecolor=case, lw=edged,
                                            linestyle=t.linestyle(prov, edged, under=line),
                                            zorder=RING_Z - 0.1)))
        arts.append(ax.add_patch(Circle((x, y), r, fill=False, edgecolor=colour, lw=line,
                                        linestyle=t.linestyle(prov), zorder=RING_Z)))
    return arts


def _words(ax: Axes, at: pd.DataFrame, v: pd.Series, colour: str, ctx: Context,
           t: Theme) -> list:
    size = np.nan_to_num(pd.to_numeric(v, errors="coerce").abs().to_numpy(float), nan=-1.0)
    order = np.argsort(-size, kind="stable")
    texts = [x if isinstance(x, str) else f"{x:g}" for x in v.to_numpy()[order]]
    clear = radius(ax, True) + RING_W_M / 2 + CASE_M + LABEL_GAP_M
    return tags(ax, at.to_numpy(float)[order], texts, colour, t, NUMBER_SHARE * TOKEN_M, clear,
                ctx.players[["x", "y"]].to_numpy(float), TOKEN_M / 2 + RING_M, (), LABEL_Z)


def key(legend: Legend, values: PerPlayer, label: str, theme: Theme | None = None,
        ax: Axes | None = None, ctx: Context | None = None,
        samples: Mapping[str, float] | None = None, vmax: float | None = None) -> None:
    """A ring's key in the legend, `label` beside it, dashed when what it marks is not real. For
    numbers, `label` heads a ring for each of `samples`, words to a value, as wide against its key
    as on the pitch of `ax` at the context's frame, `vmax` as `draw` takes it. A word needs none:
    it says what it is."""
    t = current(theme)
    dashed = (values.provenance or "measured") not in _REAL
    colour = t.colour(values.style)
    if pd.api.types.is_bool_dtype(values.values.dtype):
        legend.swatch(colour, label, kind="ring", dashed=dashed, layer=t)
        return
    if not pd.api.types.is_numeric_dtype(values.values.dtype) or not samples:
        return
    if ax is None or ctx is None:
        raise ValueError("a number's rings are keyed on the pitch's axes at the frame: pass both")
    vmax = values.vmax if vmax is None else vmax
    top = _on(values, ctx).to_numpy(float).max(initial=0.0) if vmax is None else vmax
    per_m = points_per_metre(ax)
    legend.heading(label)
    for words, value in samples.items():
        w = float(widths(np.array([value]), top)[0])
        legend.swatch(colour, words, kind="ring", dashed=dashed, width=w * per_m, layer=t)


def samples(values: PerPlayer, ctx: Context) -> dict[str, float]:
    """What a number's ring is keyed by, words to a value: the layer's samples (`PerPlayer.key`),
    or else a quarter, a half and the whole of the output's `vmax` or of the largest value on the
    frame; none for a boolean or a word, which need none."""
    v = _on(values, ctx)
    if pd.api.types.is_bool_dtype(v.dtype) or not pd.api.types.is_numeric_dtype(v.dtype):
        return {}
    top = v.to_numpy(float).max(initial=0.0) if values.vmax is None else values.vmax
    return dict(values.key) or ({f"{s:.3g}": s for s in (top / 4, top / 2, top)}
                                if top > 0 else {})


def panel(legend: Legend, values: PerPlayer, ax: Axes, ctx: Context, colours: pd.DataFrame,
          what: str, columns: bool | Sequence[str] = True, rows: bool | Collection[int] = True,
          sort: str | None = None, ascending: bool = False,
          bold: bool | Collection[int] = True, keys: bool = True,
          theme: Theme | None = None) -> None:
    """The output's table off the pitch, so the pitch keeps only the rings: under a heading
    `what`, the rings' key, then a row per player on the frame with a value, keyed by his token
    as `ax` draws it in the shirt and number colours of `colours`
    (`trackviz.viz.players.player_colours`), its cells under their columns' names. The key says
    what a ring's width is, as every mark that carries a value is labelled (`samples`); `keys`
    False leaves it out, and `theme` is the one the layer is drawn in, the legend's when None.
    Each other keyword takes the general form or the specific: `columns` True, every column the
    layer offers, in its order, or the names to list, in yours; `rows` True, every player, or a
    set of player ids; `sort` the column the rows go by, the drawn value when None, highest first
    unless `ascending`; `bold` True, the highest of each numeric column as written, False, none,
    or the rows of a set of player ids."""
    v = _on(values, ctx)
    # .array keeps an ordered category's order, which the rows go by
    df = values.cells.reindex(v.index).assign(value=v.array)
    keyed = samples(values, ctx) if keys else {}
    if keyed:
        key(legend, values, what, theme or legend.theme, ax, ctx, keyed)
    listing(legend, df.rename_axis("player_id").reset_index(), "player_id", values.table, ax, ctx,
            colours, what, columns, rows, sort, ascending, bold, not keyed)


def listing(legend: Legend, df: pd.DataFrame, who: str, table: Mapping[str, str], ax: Axes,
            ctx: Context, colours: pd.DataFrame, what: str, columns: bool | Sequence[str] = True,
            rows: bool | Collection[int] = True, sort: str | None = None,
            ascending: bool = False, bold: bool | Collection[int] = True,
            heading: bool = True) -> None:
    """A table down the column beside the pitch: `df` a row each, keyed by the player its `who`
    column names, `table` the columns it can list with their format specs, and `value` the column
    the rows go by unless `sort` names one of those; the keywords as `panel` takes them, and
    `heading` False when a key over the table already carries `what`. A cell is bold when it is
    written as its column's highest is, so values that round alike are bold alike."""
    names = offered(table, columns)
    if rows is not True:
        df = df[df[who].isin(set(rows) if rows else set())]
    if not names or df.empty:
        return
    by = "value" if sort is None else sort
    if by != "value" and by not in table:
        raise KeyError(f"rows sort by 'value' or a column of the table: "
                       f"{', '.join(table) or 'it has none'}")
    df = df.sort_values(by, ascending=ascending, kind="stable")
    if bold is True:
        strong = np.column_stack([
            np.array([cell(x, table[c]) == cell(df[c].max(), table[c]) for x in df[c]])
            if table[c] else np.zeros(len(df), bool) for c in names])
    else:
        picked = set(bold) if bold is not False else set()
        strong = np.repeat(df[who].isin(picked).to_numpy()[:, None], len(names), axis=1)
    shirts = colours.set_index("player_id")
    numbers = ctx.match.roster.set_index("player_id")["jersey_number"]
    if heading:
        legend.heading(what)
    legend.table(names, [(*shirts.loc[r[who], ["shirt", "number"]], str(int(numbers[r[who]])),
                          [cell(r[c], table[c]) for c in names], strong[k])
                         for k, r in enumerate(df.to_dict("records"))],
                 TOKEN_M * points_per_metre(ax))


def offered(table: Mapping[str, str], columns: bool | Sequence[str]) -> list[str]:
    """The table's columns to read: every one the layer offers, in its order (True), none
    (False), or those named, in the order named."""
    if isinstance(columns, bool):
        return list(table) if columns else []
    unknown = [c for c in columns if c not in table]
    if unknown:
        raise KeyError(f"the table has no {', '.join(unknown)}: it offers "
                       f"{', '.join(table) or 'nothing'}")
    return list(columns)


def cell(value: object, spec: str) -> str:
    """A table's value as written: a number in its format spec, a word as it is, nothing for a
    missing one."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return format(value, spec) if spec else str(value)
