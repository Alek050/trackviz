"""The package's layers on the 3D page: any registered layer of one frame, the package's or a
plugin's, run on a window's tracked frames and packed by output type, so the page switches it on
over the turf with no line of its own for it.

Each layer runs once a tracked frame, as the video runs it (`trackviz.viz.video.key`), on nothing
else, and a field's or a number's top that the layer sets frame by frame is held at the window's
largest (`video.held`), so a value keeps its colour and its width. Every colour and every width is
the 2D renderers', read here: a field's colours over the turf as a table of 256 levels and its
cells as levels into it (`viz.surface.table`), with the floor and the cut shade the figure draws;
a tiled field's squares in their colours and sides (`viz.surface.tile_colours`, TILE_FILL); a
lane's width and opacity (`viz.per_pair`); a ring's width (`viz.per_player`); a path's colour, the
shirt in the "kit" style (`viz.paths.path_colours`); a mark's colour (`viz.marks.colours`); each in
the full theme and in the muted one a layer that does not lead is drawn in (`Theme.muted`). So the
page computes no model and no colour: it lays each output on the turf by its type, and joins two
tracked frames as the video does, a field's levels, a lane's width, a ring's and a mark's points on
a straight line from one to the next, the marks only where each is the same mark on the next
(`video.follows`).

Five layers the page draws its own way, off the bodies as drawn or off the provider's events with
their cards, and they stay out of this export (NATIVE), as do the maps, which cover a span and draw
in 2D alone (`trackviz.maps`). Every other runs on its own defaults, OBSO on the package's
location xG (`built`). The page draws one layer at a time of each group, its first output's type's
(GROUP): a field on the turf, marks among the lines, and what hangs off players, lanes, rings and
paths, on the players. Its panel lists them by what a coach looks at, passing, space or pressing
say, each by a name and a line of plain football (PANEL, `panel`).

A build runs them in a process of their own (`start`), window by window (`run`), while the card
fits the window's bodies: that process imports this module and none of torch or MHR, builds the
layers once as `built` does, and hands back what `window` gives in the build's own process, with
what the page reads to work the layers out again on a frame with players moved
(`trackviz.viewer.moved`).

    out, arrays = export([scene.at(f) for f in range(f0, f1 + 1)], lays, order, kits)
    out, arrays, inputs = window(match_id, range(f0, f1 + 1), lays, order, kits)
    (out, arrays, inputs), seconds = start(names).submit(run, match_id, frames, order,
                                                         kits).result()
"""
from __future__ import annotations

import multiprocessing
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import pandas as pd

from .. import passing_options, style
from ..io.skillcorner import Root
from ..kitcolours import Kit
from ..layers import Context, Layer, Mark, Marks, Surface, available, get
from ..maps import Map
from ..scene import Scene
from ..viz import furniture, marks, paths, per_pair, per_player, players, surface
from ..viz.marks import colours as mark_colours
from ..viz.paths import path_colours
from ..viz.players import player_colours
from ..viz.theme import Theme, current
from ..viz.timeline import curve_colour
from ..viz.video import draws, follows, held, key, slots
from . import moved

# the layers the page draws its own way, by their name there: the vision and the offside line
# off the bodies as drawn, the passing options, the runs and the pressure off the events
NATIVE = {"vision": "vision", "offside": "offside", "passing_options": "options", "runs": "runs",
          "engagements": "press"}
GROUP = {"Surface": "turf", "Marks": "lines", "PerPair": "players", "PerPlayer": "players",
         "Paths": "players", "PerFrame": "players"}


class Said(NamedTuple):
    """A layer in the page's panel: the theme it sits under, its name there, what it shows in a
    coach's words, and its source where the layer's own credit says more than the page draws or
    the page draws the layer its own way."""

    theme: str
    label: str
    line: str
    source: str | None = None


# the panel in its order, theme by theme; the page's own five by their names there. A name is the
# 2D figure's title, or a shorter or plainer one where two layers would read alike side by side
PANEL = {
    "options": Said("Passing", "Passing options",
                    "Who can receive a pass. Wide lanes are dangerous, solid lanes are likely to "
                    "arrive.", "xThreat and xPass by SkillCorner"),
    "options_in_view": Said("Passing", "Options in view",
                            "How much of each pass the passer has in sight. A thick ring is a "
                            "team-mate in plain view."),
    "pass_lines": Said("Passing", "Options that break the lines",
                       "Passes on offer that get through or around a line of the defence."),
    "vision": Said("Passing", "What the player sees",
                   "What is in front of the player's head, minus what others block. Click "
                   "another player to see theirs.", "Vision model by Bekkers (2026)"),
    "runs": Said("Runs and movement", "Off-ball runs",
                 "Where each run started, where it is now and, faded, where it ends.",
                 "Off-ball runs by SkillCorner"),
    "movement": Said("Runs and movement", "Player movement",
                     "The last 3 seconds of every player. The arrow is where they will be in 1 "
                     "second at this speed.", "Speeds by trackviz, from SkillCorner's tracking"),
    "pitch_control": Said("Space", "Space each team controls",
                          "The areas each team holds, in its shirt colour. Where the pitch shows, "
                          "neither does."),
    "dominant_regions": Said("Space", "Space closest to each player",
                             "The area each player is the closest to."),
    "accessible_space": Said("Space", "Space within reach",
                             "Where the team on the ball can get a pass to before the other "
                             "team."),
    "obso": Said("Space", "Scoring chances",
                 "Where the team on the ball could score from next. The stronger the red, the "
                 "better the chance."),
    "press": Said("Pressing", "Who presses the ball",
                  "The defender closing down the player on the ball, and the kind of press.",
                  "On-ball engagements by SkillCorner"),
    "pressing_intensity": Said("Pressing", "Who can press whom",
                               "Which defenders can get to each attacker within 1.5 seconds."),
    "arrival_pressure": Said("Pressing", "Time on the ball",
                             "How many seconds before an opponent can get to the player on the "
                             "ball.", "Arrival times by trackviz, from Narizuka et al. (2026)"),
    "possession": Said("Pressing", "Pressure on the player",
                       "How much pressure the player on the ball is under. No ring, no pressure.",
                       "Pressure by SkillCorner"),
    "offside": Said("Defending", "Offside line",
                    "It follows the play. Once a pass is played, it stays where it was until the "
                    "next touch.", "Law 11 by trackviz, on the players' bodies"),
    "last_line": Said("Defending", "Height of the defensive line",
                      "How far the last defender is from their own goal."),
    "defensive_lines": Said("Defending", "Defensive lines",
                            "The lines the defence is set up in. Shown only when it is "
                            "organised."),
    "block": Said("Defending", "Defensive block",
                  "The shape of the team without the ball, goalkeeper included, and how wide and "
                  "deep it is."),
    "marking": Said("Defending", "Who marks whom",
                    "Which attacker each defender has. Shown only when the defence is "
                    "organised."),
    "cover_shadow": Said("Defending", "Cover shadows",
                         "The dangerous space each defender takes away. A thicker ring is more "
                         "space."),
    "formations": Said("Team shape", "Formations and roles",
                       "How each team is set up over 5 seconds, and who plays where."),
    "phases": Said("Team shape", "Phase of play",
                   "The moment of the game for both teams, and where the ball was when it "
                   "began."),
}
LEVELS, MISSING = 254, 255             # a field's levels run 0 to LEVELS; MISSING has no value
KINDS = ("point", "label", "line", "polygon", "star")
_REAL = ("measured", "provider model", "derived")
_STARTED: list[Layer] = []             # the layers a process of `start` built, which `run` runs


def default() -> list[str]:
    """The registered layers the page draws by output type: every one but NATIVE's and the maps,
    which cover a span of the match and are drawn in 2D alone (`trackviz.maps`)."""
    return sorted(n for n, cls in available().items()
                  if n not in NATIVE and not issubclass(cls, Map))


def panel(names: Sequence[str]) -> list[dict]:
    """The page's panel for the layers `names` and the page's own: each in PANEL's order by its
    name, with its theme, label, line and source. A layer PANEL does not hold, a plugin's, is not
    here, and the page lists it last by its title and its credit. It travels in the page's index
    and not in the windows, so a word changes with no window built again."""
    return [{"name": n, **said._asdict()} for n, said in PANEL.items()
            if n in NATIVE.values() or n in names]


def built(names: Sequence[str]) -> list[Layer]:
    """The layers `names` as the page runs them, each on its own defaults but OBSO, which draws
    nothing without an xG and no one can give it one from the page: it takes the package's
    location xG (`trackviz.xg`), the one the search's "danger" objective reads, named so in its
    credit. The xG is imported here, where OBSO asks for it: `trackviz.annealing` needs the
    `models` extra, which this module does not."""
    if "obso" not in names:
        return [get(n) for n in names]
    from ..annealing import package_xg
    xg = package_xg()
    return [get(n, xg=xg, xg_name="trackviz's location xG") if n == "obso" else get(n)
            for n in names]


def drawing() -> dict:
    """The measures the page draws the output types with, the 2D renderers' own: the comet of a
    path or a run (`trackviz.style`, COMET_M and the rest), a lane's widths, start and opacity
    (`viz.per_pair`) and the power its passing options' xThreat is widened by
    (`trackviz.passing_options`), a mark's fill, edge, line and dot (`viz.marks`), a ring's width
    and a number's ring's from its least to its widest (`viz.per_player`), a velocity's arrow
    (`viz.paths`), the tokens, the ball and the carrier's ring of the page's 2D board
    (`viz.players`), and the levels a field's cells travel as (LEVELS, MISSING)."""
    return {"comet": {"widths": style.COMET_M, "alphas": style.COMET_ALPHA,
                      "under": style.UNDER_M, "under_share": style.UNDER_SHARE,
                      "ahead": style.AHEAD_ALPHA, "bold": style.BOLD,
                      "bold_ahead": style.BOLD_AHEAD_ALPHA},
            "lane": {"widths": per_pair.WIDTH_M, "start": per_pair.START_M,
                     "share": per_pair.START_SHARE, "alpha": per_pair.ALPHA,
                     "power": passing_options.POWER},
            "marks": {"fill": marks.FILL_ALPHA, "edge": marks.EDGE_M, "line": marks.LINE_M,
                      "point": marks.POINT_M},
            "ring": per_player.RING_W_M, "ring_value": per_player.VALUE_W_M,
            "arrow": {"seconds": paths.ARROW_S, "sizes": paths.ARROW_M},
            "board": {"token": style.TOKEN_M, "number": players.NUMBER_SHARE,
                      "ball": players.BALL_M, "carrier": players.RING_M},
            "field": {"levels": LEVELS, "missing": MISSING}}


def window(match_id: int, frames: Sequence[int], lays: Sequence[Layer], order: Sequence[int],
           kits: Mapping[str, Kit], root: Root = None
           ) -> tuple[list[dict], dict[str, np.ndarray], list[dict]]:
    """`export` of the layers over a match's tracked `frames`, in one process (a pool of a layer
    a process reloads the match's scene in each and was slower on the clip measured), and what
    the page reads to work them out again on a frame with players moved
    (`trackviz.viewer.moved.window`), its arrays beside the fields'."""
    scene = Scene.load(match_id, root)
    contexts = [scene.at(f) for f in frames]
    rows, arrays = export(contexts, lays, order, kits)
    held, per_frame = moved.window(contexts, order)
    return rows, arrays | held, per_frame


def start(names: Sequence[str]) -> ProcessPoolExecutor:
    """One process for the layers `names`, which `run` takes window by window, so a window's
    layers run on the processor while the card fits its bodies. It is spawned, never forked from
    a build that holds the card, and imports this module and what its layers need, which loads
    torch where unravelsports' Pressing Intensity runs (`import unravel` does), and neither the
    avatar nor MHR, which no layer reads."""
    return ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_build, initargs=(tuple(names),))


def _build(names: tuple[str, ...]) -> None:
    _STARTED[:] = built(names)


def run(match_id: int, frames: Sequence[int], order: Sequence[int], kits: Mapping[str, Kit],
        root: Root = None) -> tuple[tuple[list[dict], dict[str, np.ndarray], list[dict]], float]:
    """`window` of the layers `start` built, in its process, and the seconds it took there."""
    t0 = time.perf_counter()
    return window(match_id, frames, _STARTED, order, kits, root), time.perf_counter() - t0


def export(contexts: Sequence[Context], lays: Sequence[Layer], order: Sequence[int],
           kits: Mapping[str, Kit], theme: Theme | None = None, prefix: str = "L"
           ) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Each layer of `lays` on each frame of `contexts`, packed for the page: a row per layer,
    its name, its title on the first frame it draws on, credit, group, provenance, whether it
    recomputes and whether it is drawn whole whoever the panel picks (`Layer.whole`), and its
    outputs, each by its type with a payload per frame (None where it draws nothing on the
    frame), and the arrays the fields' levels travel in, named after `prefix`. `order` is the
    window's players in page order, whose slots the payloads name; `kits` the match's
    (`trackviz.kitcolours.match_kits`); `theme` the page's, trackviz's dark one when None."""
    if any(isinstance(lay, Map) for lay in lays):
        raise ValueError("a map covers a span of the match and is drawn in 2D alone, never on "
                         "the 3D page (trackviz.maps)")
    t = current(theme)
    keys = held([key(c, lays) for c in contexts])
    slot = {int(p): i for i, p in enumerate(order)}
    rows, arrays = [], {}
    for i, lay in enumerate(lays):
        found: dict[tuple, list] = {}
        for f, k in enumerate(keys):
            for s, o in zip(slots(k.outputs[i]), k.outputs[i]):
                found.setdefault(s, [None] * len(keys))[f] = o
        outs = _drawn(list(found.values()))
        shown = next((f for f in range(len(keys)) if any(o[f] is not None for o in outs)), 0)
        outputs = [_output(f"{prefix}{i}_{j}", o, contexts, slot, kits, t, arrays)
                   for j, o in enumerate(outs)]
        rows.append({"name": lay.name, "title": lay.title(keys[shown].context),
                     "credit": lay.credit(),
                     "group": GROUP[outputs[0]["type"] if outputs else "Marks"],
                     "provenance": lay.provenance, "recomputes": lay.recomputes,
                     "whole": lay.whole, "outputs": outputs})
    return rows, arrays


def _drawn(found: list[list]) -> list[list]:
    """A layer's output slots over the frames with None where one draws nothing
    (`viz.video.draws`) and the slots that never draw left out, so the title, the group, the key
    and the colours the page reads once for the window come off a frame that draws: a window can
    start with the ball out of play, where an output is empty. They come as they are where the
    layer draws on no frame, whose title says why."""
    drawn = [[o if o is not None and draws((o,)) else None for o in outs] for outs in found]
    return [outs for outs in drawn if any(o is not None for o in outs)] or found


def _output(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
            kits: Mapping[str, Kit], t: Theme, arrays: dict) -> dict:
    """One output slot of a layer over the frames: its type, heading, style, whether it is drawn
    dashed, what its type keeps for the window, and its payload per frame."""
    first = next(o for o in outs if o is not None)
    kind = type(first).__name__
    pack = {"Surface": _field, "PerPair": _lanes, "PerPlayer": _rings, "Paths": _paths,
            "Marks": _marks, "PerFrame": _curve}[kind]
    static, frames = pack(name, outs, contexts, slot, kits, t, arrays)
    dashed = any(o is not None and (o.provenance or "measured") not in _REAL for o in outs)
    return {"type": kind, "heading": first.heading, "style": first.style, "dashed": dashed,
            **static, "frames": frames}


def _both(colours: Sequence[str], muted: Sequence[str]) -> dict:
    return {"colours": list(colours), "muted": list(muted)}


def _table(rgba: np.ndarray) -> list[list[int]]:
    """A colour table as the page reads one: RGBA bytes a row."""
    return np.rint(np.clip(rgba, 0, 1) * 255).astype(int).tolist()


def _field(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A Surface: its colour tables over the turf, full and muted, and per frame its grid and
    where its levels start in the array `name`; or, tiled, each tile's centre, half sides and
    colour; a coloured shade as levels of a second table, under the field."""
    first = next(o for o in outs if o is not None)
    tiled, shaded = first.size is not None, first.shade is not None and first.shade_style != "cut"
    themes = (t, t.muted())
    sheet = contexts[0].match.sheet
    ends = first.ends or (tuple(sheet.get(f"{s}_team", {}).get("short_name", s)
                                for s in first.teams) if first.teams else ("Low", "High"))
    if tiled:
        static = {"tiles": [_table(surface.tile_colours(first, kits, th, 257)) for th in themes]}
    else:
        # the top the levels are read against, held for the window (`held`), which a frame worked
        # out again on the page with players moved keeps, so its colours mean what the window's do
        static = {"floor": first.floor, "top": first.vmax or 1.0,
                  "table": [_table(surface.table(first, kits, th, "turf")) for th in themes]}
        if shaded:
            static["shade"] = [_table(surface.shade_colormap(first.shade_style, th, "turf")(
                np.linspace(0, 1, 256))) for th in (t, t.muted())]
    frames, levels, shades = [], [], []
    at = 0
    for o in outs:
        if o is None:
            frames.append(None)
            continue
        x, y, v, size, shade = _ascending(o)
        top = o.vmax or 1.0
        if tiled:
            on = np.nan_to_num(size, nan=0.0) > 0
            on &= np.isfinite(v)
            gx, gy = np.meshgrid(x, y)
            half = surface.TILE_FILL * np.sqrt(size[on])[:, None] * np.array(
                [_step(x), _step(y)]) / 2
            ci = np.rint(np.clip(v[on] / top, 0, 1) * 256).astype(int)
            frames.append([[round(a, 2), round(b, 2), round(c, 3), round(d, 3), int(e)]
                           for a, b, (c, d), e in zip(gx[on], gy[on], half, ci)])
            continue
        low = -o.floor / (1 - o.floor) * top
        level = np.clip((v - low) / (top - low), 0, 1)
        if o.shade is not None and o.shade_style == "cut":
            level = level * (1 - np.nan_to_num(o.shade, nan=0.0))
        cells = np.where(np.isfinite(v), np.rint(level * LEVELS), MISSING).astype(np.uint8)
        levels.append(cells.ravel())
        if shaded:
            shades.append(np.rint(np.clip(np.nan_to_num(shade, nan=0.0), 0, 1) * LEVELS)
                          .astype(np.uint8).ravel())
        frames.append({"grid": [float(x[0]), _step(x), len(x), float(y[0]), _step(y), len(y)],
                       "at": at})
        at += cells.size
    if levels:
        arrays[name] = np.concatenate(levels)
        if shaded:
            arrays[f"{name}s"] = np.concatenate(shades)
    return static | {"ends": list(ends), "array": name}, frames


def _ascending(o: Surface) -> tuple[np.ndarray, ...]:
    """The cell centres in ascending order, and the values, sizes and shade turned to match."""
    x, y = np.asarray(o.x, float), np.asarray(o.y, float)
    grids = [None if g is None else np.asarray(g, float) for g in (o.values, o.size, o.shade)]
    if len(x) > 1 and x[1] < x[0]:
        x, grids = x[::-1], [g if g is None else g[:, ::-1] for g in grids]
    if len(y) > 1 and y[1] < y[0]:
        y, grids = y[::-1], [g if g is None else g[::-1] for g in grids]
    return x, y, *grids


def _step(a: np.ndarray) -> float:
    return float(a[1] - a[0]) if len(a) > 1 else 1.0


def _lanes(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A PerPair: per frame each lane on the window's players, [from, to, width in metres at the
    far end, opacity, left edge, right edge], an edge an index into the output's colours or -1,
    and its key, words to widths."""
    first = next(o for o in outs if o is not None)
    roles = [first.style]
    frames = []
    for o in outs:
        if o is None:
            frames.append(None)
            continue
        df = o.pairs[o.pairs["from_id"].isin(slot) & o.pairs["to_id"].isin(slot)
                     & o.pairs["value"].notna()]
        top = "strength" not in df
        lanes = []
        for row in df.to_dict("records"):
            s = 1.0 if top else row["strength"]
            alpha = per_pair.ALPHA[0] + per_pair.ALPHA[1] * (
                0.0 if pd.isna(s) else float(np.clip(s, 0, 1)))
            edge = row.get("edge")
            sides = edge.split("|") if isinstance(edge, str) and edge else []
            sides = (sides * 2)[:2] if sides else []
            for r in sides:
                if r not in roles:
                    roles.append(r)
            e = [roles.index(r) for r in sides] or [-1, -1]
            lanes.append([slot[int(row["from_id"])], slot[int(row["to_id"])],
                          round(float(per_pair.width(row["value"])), 3), round(alpha, 3), *e])
        frames.append(lanes)
    static = _both([t.colour(r) for r in roles], [t.muted().colour(r) for r in roles])
    static["key"] = {w: round(float(per_pair.width(v)), 3) for w, v in first.key.items()}
    return static, frames


def _rings(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A PerPlayer: per frame the rings, [slot, width in metres], a boolean's RING_W_M wide and a
    number's widening with its share of the top (`viz.per_player.widths`), and the words,
    [slot, text]; and its key, words to widths under the same top."""
    first = next(o for o in outs if o is not None)
    if first.style == "kit":
        raise ValueError("a value per player is drawn in a role's colour, not in the kits")
    frames = []
    for o in outs:
        if o is None:
            frames.append(None)
            continue
        v = o.values[o.values.index.isin(slot) & o.values.notna()]
        rings, words = [], []
        if pd.api.types.is_bool_dtype(v.dtype):
            rings = [[slot[int(p)], per_player.RING_W_M] for p in v.index[v.to_numpy(bool)]]
        elif pd.api.types.is_numeric_dtype(v.dtype):
            w = per_player.widths(v.to_numpy(float), o.vmax)
            rings = [[slot[int(p)], round(float(x), 3)] for p, x in zip(v.index, w) if x > 0]
        else:
            words = [[slot[int(p)], x if isinstance(x, str) else f"{x:g}"]
                     for p, x in v.items()]
        frames.append({"rings": rings, "words": words})
    static = _both([t.colour(first.style)], [t.muted().colour(first.style)])
    static["key"] = {w: round(float(x), 3) for w, x in zip(first.key, per_player.widths(
        np.array(list(first.key.values()), float), first.vmax))}
    static["top"] = first.vmax              # the window's held top, as a field's (`_field`)
    return static, frames


def _paths(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A Paths: per frame each path on the window's players, a player's or each of his own
    (`Paths.keys`), [slot, colour, points (x, y in centimetres, flat), the index of its head, the
    point at the frame, the velocity there or None, its strength]; the comet's widths and
    opacities the page reads from `drawing`, `trackviz.style`'s. A player's paths share his slot,
    and between two tracked frames the page carries each head to the first path of its slot on the
    next, so a second path's head of one player is carried towards his first's."""
    first = next(o for o in outs if o is not None)
    full, muted, frames = [], [], []
    for o, ctx in zip(outs, contexts):
        if o is None:
            frames.append(None)
            continue
        table = player_colours(ctx, kits) if o.style == "kit" else None
        hues, quiet = path_colours(o, table, t), path_colours(o, table, t.muted())
        now, drawn = int(np.floor(float(ctx.frame["frame_id"]))), []
        for _, g in o.points.groupby(o.keys, sort=False):
            pid = g["player_id"].iloc[0]
            if int(pid) not in slot:
                continue
            g = g.sort_values("frame_id", kind="stable")
            f = g["frame_id"].to_numpy()
            if not (f <= now).any():
                continue
            if hues[pid] not in full:
                full.append(hues[pid])
                muted.append(quiet[pid])
            head = int(np.flatnonzero(f <= now)[-1])
            xy = np.rint(g[["x", "y"]].to_numpy(float) * 100).astype(int).ravel().tolist()
            v = (g[["vx", "vy"]].to_numpy(float)[head] if {"vx", "vy"} <= set(g.columns)
                 and f[head] == now else np.full(2, np.nan))
            s = float(g["strength"].iloc[0]) if "strength" in g else 1.0
            drawn.append([slot[int(pid)], full.index(hues[pid]), xy, head,
                          None if not np.isfinite(v).all() else np.round(v, 3).tolist(),
                          round(s, 3)])
        frames.append(drawn)
    # the underlay a colour needs to read on the turf, as the figure's casing (`Theme.case`)
    cases = [t.case(c, t.palette.surfaces["turf"]) for c in full]
    return _both(full, muted) | {"bold": bool(first.bold), "cases": cases}, frames


def kit_marks(kits: Mapping[str, Kit], theme: Theme | None = None) -> list[dict[str, str]]:
    """The colour a mark in the kits takes for each team, in the full theme and in the muted one
    (`viz.marks.colours`), read once, since the kits' shared lightness is a search
    (`style.team_ends`): what `_marks` draws a team's marks in, and the page a moved frame's."""
    t = current(theme)
    teams = Marks(marks=tuple(Mark("point", np.zeros((1, 2)), team=s) for s in ("home", "away")),
                  style="kit")
    return [dict(zip(("home", "away"), mark_colours(teams, kits, th))) for th in (t, t.muted())]


def _marks(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A Marks: per frame each mark, [kind, colour, points (x, y in centimetres, flat), words,
    team], its kind an index into KINDS, its team "home", "away" or None, which the panel's
    choice of whom to draw for reads, a star its outline at the dot's area (`viz.furniture.star`),
    and whether the frame's marks are carried to the next tracked frame's, where each is the same
    mark there (`video.follows`), else held. The colours are `viz.marks.colours`', a team's read
    once for the window, since the "kit" style's shared lightness is a search
    (`style.team_ends`)."""
    kit = any(o is not None and o.style == "kit" for o in outs)
    hue = kit_marks(kits, t) if kit else None
    full, muted, frames = [], [], []
    for o in outs:
        if o is None:
            frames.append(None)
            continue
        drawn = []
        for m in o.marks:
            if m.kind == "arrow" or m.glyph == "disc":
                raise ValueError(f"{name}: the 3D page draws points, labels, lines, polygons and "
                                 "stars, and an arrow or a disc is drawn in 2D alone")
            c, q = (hue[k][m.team] if o.style == "kit" else th.colour(o.style)
                    for k, th in enumerate((t, t.muted())))
            if c not in full:
                full.append(c)
                muted.append(q)
            at = np.asarray(m.xy, float)[:, :2]
            star = m.glyph == "star"
            if star:
                at = furniture.star(at[0], marks.POINT_M / 2 * furniture.STAR_AREA)
            xy = np.rint(at * 100).astype(int).ravel().tolist()
            drawn.append([KINDS.index("star" if star else m.kind), full.index(c), xy, m.text,
                          m.team])
        frames.append(drawn)
    carry = [o is not None and n is not None and follows(o.marks, n.marks)
             for o, n in zip(outs, outs[1:])] + [False]
    return {**_both(full, muted), "carry": carry}, frames


def _curve(name: str, outs: list, contexts: Sequence[Context], slot: Mapping[int, int],
           kits: Mapping[str, Kit], t: Theme, arrays: dict) -> tuple[dict, list]:
    """A PerFrame: its value per frame, None where it has none, with the axis's far end, which
    way it rises and its unit."""
    first = next(o for o in outs if o is not None)
    values = [None if o is None or not np.isfinite(o.value) else round(float(o.value), 4)
              for o in outs]
    known = [v for v in values if v is not None]
    top = first.vmax or (max(known) if known else 1.0)
    return (_both([curve_colour(first, t)], [curve_colour(first, t.muted())])
            | {"vmax": top, "rising": first.rising, "unit": first.unit}), values
