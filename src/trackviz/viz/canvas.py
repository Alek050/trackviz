"""A figure ready for layers at a fixed size, so it goes into a slide or a page as it is: 16:9 or
4:3 (SIZES), PowerPoint's two slides at one height, whichever the pitch fills more, or a size of
one's own (`size=`), a paper's say. The header, the pitch at its true aspect, the legend and the
footer are laid out in inches: the pitch as large as the frame lets it be and never stretched,
what is left beside it going to the column beside the pitch, the rest round the whole, centred. A
window of the pitch takes the box the whole pitch would, as large as its aspect lets it and centred
in it, and a half stands upright, its goal on top, as a set piece is drawn (`trackviz.viz.turn`).

Everything lines up on the pitch as the eye sees it, its lines on the flat pitch and the turf's
edge on the turf, or the whole pitch's for a window lying in its box: the title, the chips, the
score under them and the caption start on its left edge, and the chips' row and the score's share
one width; the title stops where the logo starts and the caption where the credit starts, each on
as many even lines as it needs, the caption's last on the credit's baseline. The legend is a band
GAP_IN under the pitch, from its left edge to no further than its right, and the logo and the
credit end on its right edge; a legend beside the pitch (`legend="side"`) starts on its top edge
and reaches the frame's right margin, and the logo and the credit end on that legend's right edge.
The header is as tall as what it holds, and the gaps between the blocks are fixed in inches, so
the space reads as one rhythm whatever the theme's type size. An optional crest takes the
header's left and the title moves along for it; the logo is the theme's, any image.

`figure` draws any layers at a frame on that canvas by the output types they return, the same
standard figure for a layer of the package and for one from another package: its keys in a band
under the pitch when they fit one row of it, else in the column beside it, which also lists a
layer's table. Its pitch keeps the model's marks alone and its legend says what they are, the
carrier's ring included; the words a layer offers on the pitch are drawn only when asked
(`tags=`). A value per frame goes on the timeline, a strip under the pitch, and a figure with it
keys its legend in the column (`trackviz.viz.timeline`); one of the provider's filters
(`preset=`) keeps only the events it selects and marks them along the half
(`trackviz.presets`). A map draws over its span with no player, ball or ring, the span in the
score bug, and in its legend the count in a disc of what counts events and the attacking direction
(`trackviz.maps`).

A frame with players moved on it (`trackviz.whatif.move`) is drawn as what it is, not real: each
moved player's token edged in dashes, a dot where he really was joined to him by a dashed line,
every layer that recomputes drawn on the moved positions, and at the foot of the legend what the
frame does not offer and who was moved.

    c = canvas_for(match, title="Space each team controls")
    ...                                   # layers draw on c.ax in metres, and add rows to c.legend
    c.save("figure.png")

    figure(scene, 28183, [layers.get("pressing_intensity")], legend="side").save("pressing.png")
    figure(scene, whatif.move(scene.at(frame_id), {player_id: (-32.5, 3.5)}), [layers.get("block")])
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .. import presets, style, whatif
from ..kitcolours import Kit, match_kits
from ..layers import Context, Marks, Output, Paths, PerFrame, PerPair, PerPlayer, Surface, run
from ..maps import Map, Stretch
from . import furniture, marks, paths, per_pair, per_player, pitch, players, surface, turn
from . import timeline as viz_timeline
from . import who as viz_who
from .theme import BODY_PT, Theme, current

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from mplsoccer import Pitch

    from ..io import Match
    from ..layers import Layer
    from ..scene import Scene

# The sizes a figure takes, PowerPoint's widescreen and standard slides in inches, one height so a
# deck mixes them
SIZES = {"16:9": (13.33, 7.5), "4:3": (10.0, 7.5)}
# The layout in inches, kept from the figures this standard grew from: the pad between a block and
# the pitch's box, the margin, on all four sides so the frame is even, the gap to the legend and the
# column's least width at the body size BODY_PT, which it scales with
PAD_IN, GAP_IN, LEGEND_IN = 0.05, 0.25, 2.60
LEFT_IN = RIGHT_IN = PAD_TOP_IN = PAD_BOTTOM_IN = 0.30
# the rows a band asked for (legend="bottom") grows to: each row shortens the pitch, so `figure`
# keeps its own band to one row and takes the column past it
LEGEND_ROWS_MAX = 2
# the least share of the frame's height the pitch keeps, as the eye sees it: a title that wraps
# into a header too narrow for it shrinks the pitch, whose header narrows again, and settled with
# the pitch at 35 % of the height where the narrow cases of tests/test_canvas.py that lay out
# keep 51 % at the least; set between the two
MIN_PITCH = 0.45
ON_THE_BALL = "On the ball"         # the key of the ring every figure draws round the carrier
# the way a map's team in focus attacks, left to right as tracked, as each turn draws it
TOWARDS = {0: "right", 1: "up", -1: "down"}
# a moved frame's two groups at the foot of the legend, and the words of its keys
MOVED, NOT_OFFERED = "Moved players", "Not on a moved frame"
MOVED_KEYS = {"token": "Moved, not real", "origin": "Where he really was",
              "velocity": "Moved velocity", "metres": "Moved m"}


@dataclass
class Canvas:
    """A laid-out figure: `ax` is the pitch in metres, `legend` the band or the column (None
    without one), `theme` what everything is drawn in, `edges` the pitch as the eye sees it, or
    the whole pitch's box a lying window sits in, (left, bottom, right, top) in inches, which
    everything else lines up on, `turn` how the pitch is drawn: 0 lying as tracked, 1 or -1
    upright with that goal on top, where a frame is drawn turned (`trackviz.viz.turn.context`),
    and `strip` the timeline's box under the pitch, (left, bottom, width, height) in inches, None
    without one."""

    fig: Figure
    ax: Axes
    pitch: Pitch
    legend: furniture.Legend | None
    theme: Theme
    edges: tuple[float, float, float, float]
    turn: int = 0
    strip: tuple[float, float, float, float] | None = None

    def save(self, path: str | Path, **kwargs: object) -> Path:
        """The figure to `path` at the theme's dpi, on its stage, at exactly its size, drawn in
        the theme's settings (`Theme.rcparams`), which matplotlib reads when it draws: the
        unhinted text that keeps everything placed by its ink where it was measured, and a PDF's
        fonts as TrueType."""
        out = Path(path)
        with self.theme:
            self.fig.savefig(out, dpi=self.theme.dpi, facecolor=self.theme.palette.stage,
                             bbox_inches=None, **kwargs)
        return out


def canvas(length: float, width: float, title: str, chips: tuple[str, ...] = (),
           caption: str = "", legend: bool | str = "bottom", turf: bool = False,
           theme: Theme | None = None, crest: str | None = None, bug: dict | None = None,
           size: str | tuple[float, float] | None = None, legend_rows: int = 1,
           layers: Sequence[Layer] = (), window: pitch.Window = None,
           grid: pitch.Grid = False, vertical: bool | None = None,
           strip: float = 0.0) -> Canvas:
    """An empty figure for a pitch of `length` by `width` metres: the header with `title` (what the
    picture shows, never a model's name), `chips`, an optional score `bug` (`furniture.scorebug`'s
    keywords) and an optional `crest` image, the pitch, the legend, and the footer with `caption`
    and the theme's credit. With no caption, `layers`, the layers the figure draws, give theirs,
    each one's plain credit (`Layer.credit`, "Pitch control by databallpy"), so a reader sees
    which model drew it. The figure is `size`, "16:9" or "4:3" (SIZES) or (width, height) in
    inches, or, None, whichever of the two the pitch fills more. The title stops where the logo
    starts and the caption where the credit starts, each on as many even lines as it needs, and
    the header and the footer grow for them; where the lines they need leave the pitch no room, it
    fails, naming what to shorten. The legend is a band of `legend_rows` rows under the pitch
    ("bottom", or True), a column beside it ("side"), as wide as the frame leaves it and
    LEGEND_IN at the least, or none (False). A `window` shows a half of the pitch or a box of
    one's own (`pitch.view`), lying in the box the whole pitch would take, as large as its
    aspect lets it, with the same header and footer; a half stands upright, its goal on top,
    unless `vertical` is False, and `vertical=True` stands the whole pitch or a box up too
    (`trackviz.viz.turn`), the canvas's `turn` saying how. `grid` draws the provider's channels
    and thirds, or one of the two ("channels", "thirds"). `strip`, in inches, leaves a strip that
    tall under the pitch for the timeline, GAP_IN from it and from the band under it, as wide as
    the pitch (`trackviz.viz.timeline`). An empty chip, a sheet's missing round say, is left
    out."""
    import matplotlib.pyplot as plt
    chips = tuple(c for c in chips if c)
    if not caption:
        caption = " · ".join(dict.fromkeys(c for c in (lay.credit() for lay in layers) if c))
    place = "bottom" if legend is True else legend or None
    if place not in (None, "bottom", "side"):
        raise ValueError(f"legend is 'bottom', 'side', True or False, not {legend!r}")
    t = current(theme)
    legend_in = LEGEND_IN * t.size / BODY_PT
    rows = furniture.header_rows(chips, bug)
    _, bottom, _, top = furniture.ink("Hg", t.font("caption"))
    lead = furniture.TITLE_LEADING * t.font("caption")["size"]
    band = furniture.Legend.band(t, legend_rows) if place == "bottom" else 0.0
    side = place == "side"

    s = turn.sense(window, vertical)
    real = pitch.view(length, width, window)
    # a window lying as tracked is laid out in the box the whole pitch would take, and sits in it
    inside = window is not None and not s
    laid = pitch.view(length, width) if inside else real
    shown = turn.box(laid, s)
    # the empty room round the flat pitch's lines, (left, bottom, right, top) in metres; the band
    # keeps GAP_IN from the pitch as the eye sees it, its lines or the turf's edge
    room = (0.0,) * 4 if turf else turn.rooms(pitch.rooms(length, width, laid), s)
    span_x, span_y = shown[1] - shown[0], shown[3] - shown[2]
    # what lies under the pitch takes that room only where it is empty, outside the pitch: past the
    # halfway line of an upright half the touchlines, the circle and the players go on
    empty = room[1] if -shown[2] >= (length if s else width) / 2 else 0.0

    def layout(frame: tuple[float, float], lines: int, notes: int) -> dict | None:
        """Where everything goes in a `frame` (width, height) in inches, for a title of `lines`
        lines and a caption of `notes`: the pitch as large as the frame's height and width let it
        be, what is left beside it the column's, the rest round the whole, centred; None where
        the pitch finds no room."""
        fw, fh = frame
        head = furniture.metrics(t, rows, lines)["block"] / 72
        foot_top = PAD_BOTTOM_IN + (top - bottom + max(notes - 1, 0) * lead) / 72 + PAD_IN
        below = (foot_top + (GAP_IN + band if place == "bottom" else 0.0)
                 + (GAP_IN + strip if strip else 0.0))
        drop = empty if place == "bottom" or strip else 0.0

        def wide(per_m: float) -> float:
            # the room round the lines may sit in the margin, never past the frame
            ins = [r * per_m for r in room]
            right = GAP_IN + legend_in + RIGHT_IN if side else max(RIGHT_IN, ins[2]) - ins[2]
            return max(LEFT_IN, ins[0]) - ins[0] + span_x * per_m + right

        per_m = (fh - PAD_TOP_IN - head - PAD_IN - below) / (span_y - drop)
        if per_m <= 0 or wide(0.0) >= fw:
            return None
        if wide(per_m) > fw:            # the width binds: the largest scale that fits it
            lo, hi = 0.0, per_m
            for _ in range(48):
                lo, hi = (((lo + hi) / 2, hi) if wide((lo + hi) / 2) <= fw
                          else (lo, (lo + hi) / 2))
            per_m = lo
        ins = [r * per_m for r in room]
        box_w, box_h = span_x * per_m, span_y * per_m
        spare_x = fw - wide(per_m)
        spare_y = fh - (below - drop * per_m + box_h + PAD_IN + head + PAD_TOP_IN)
        ox, oy = (0.0 if side else spare_x / 2), spare_y / 2
        box = (ox + max(LEFT_IN, ins[0]) - ins[0], oy + below - drop * per_m, box_w, box_h)
        edges = (box[0] + ins[0], box[1] + ins[1], box[0] + box_w - ins[2],
                 box[1] + box_h - ins[3])
        start = box[0] + box_w + GAP_IN if side else None
        column = legend_in + spare_x if side else 0.0
        return {"box": box, "edges": edges, "start": start, "column": column,
                "right": start + column if side else edges[2],
                "top": box[1] + box_h + PAD_IN + head, "foot_top": oy + foot_top,
                "strip": oy + foot_top + (band + GAP_IN if place == "bottom" else 0.0),
                "base": oy + PAD_BOTTOM_IN - bottom / 72}

    def fit(frame: tuple[float, float]) -> tuple:
        """The title's and the caption's lines in a `frame`, and the layout they settle on: a
        taller header or footer shrinks the pitch and, with it, the room for a line, so each pass
        adds lines to the title or the caption, at most one per word."""
        lines, notes = [title], [caption] if caption else []
        for _ in range(len(title.split()) + len(caption.split()) + 1):
            g = layout(frame, len(lines), len(notes))
            if g is None:
                break
            wrapped = furniture.wrap(title, t.font("title"), furniture.title_room(
                t, g["edges"][0], g["right"], rows, len(lines), crest, g["start"]))
            noted = (furniture.wrap(caption, t.font("caption"),
                                    furniture.caption_room(t, g["edges"][0], g["right"],
                                                           g["start"]))
                     if caption else [])
            settled = len(wrapped) <= len(lines) and len(noted) <= len(notes)
            lines, notes = wrapped, noted
            if settled:
                g = layout(frame, len(lines), len(notes))
                if g is None or g["edges"][3] - g["edges"][1] < MIN_PITCH * frame[1]:
                    break
                return lines, notes, g
        raise ValueError(f"the title and the caption find no lines that fit what the header, the "
                         f"legend and the footer leave of a figure {frame[0]:g} by {frame[1]:g} "
                         "in: shorten them, give the legend fewer rows, a column beside the pitch "
                         "or none, or the figure a larger size")

    fitted, failed = [], None
    for frame in ([_frame(size)] if size is not None else list(SIZES.values())):
        try:
            fitted.append((frame, *fit(frame)))
        except ValueError as e:
            failed = e
    if not fitted:
        raise failed
    frame, lines, notes, g = max(fitted, key=lambda f: _share(f[3]["edges"], f[0]))

    fw, fh = frame
    box, edges, start, right = g["box"], g["edges"], g["start"], g["right"]
    if inside:
        # the window as large as its aspect lets it in the whole pitch's box, centred in it
        k = min(box[2] / (real[1] - real[0]), box[3] / (real[3] - real[2]))
        w, h = (real[1] - real[0]) * k, (real[3] - real[2]) * k
        box = (box[0] + (box[2] - w) / 2, box[1] + (box[3] - h) / 2, w, h)
    with t:
        fig = plt.figure(figsize=(fw, fh))
        ax = fig.add_axes([box[0] / fw, box[1] / fh, box[2] / fw, box[3] / fh])
        drawn = pitch.draw(ax, length, width, t, turf=turf, window=window, grid=grid, turn=s)
        furniture.header(fig, edges[0], g["top"], right, "\n".join(lines), chips, t, crest, bug,
                         start)
        lg = None
        if side:
            lg = furniture.Legend(fig, (start, edges[1], g["column"], edges[3] - edges[1]), t)
        elif place == "bottom":
            lg = furniture.Legend(fig, (edges[0], g["foot_top"], edges[2] - edges[0], band), t,
                                  flow="across")
        furniture.footer(fig, edges[0], g["base"], right, t, "\n".join(notes), start)
    under = (edges[0], g["strip"], edges[2] - edges[0], strip) if strip else None
    return Canvas(fig, ax, drawn, lg, t, edges, s, under)


def _frame(size: str | tuple[float, float]) -> tuple[float, float]:
    """A figure's size in inches: one of SIZES by name, or a (width, height) of one's own."""
    if isinstance(size, str):
        if size not in SIZES:
            raise ValueError(f"size is {', '.join(SIZES)} or (width, height) in inches, "
                             f"not {size!r}")
        return SIZES[size]
    w, h = (float(v) for v in size)
    if not (w > 0 and h > 0):
        raise ValueError(f"a size is a width and a height over 0 inches, not {size!r}")
    return w, h


def _share(edges: tuple[float, float, float, float], frame: tuple[float, float]) -> float:
    """How much of a frame the pitch takes as the eye sees it."""
    return (edges[2] - edges[0]) * (edges[3] - edges[1]) / (frame[0] * frame[1])


def chips(match: Match) -> tuple[str, str, str, str]:
    """The match sheet's context as chips: the competition and its season, the round, the two
    teams, and the date (the sheet's, in UTC). One the sheet does not carry is empty, and a
    canvas leaves it out: a provider's sheet read through kloppy has no competition or round."""
    s = match.sheet
    edition = s.get("competition_edition")
    competition = (f"{edition['competition']['name']} {edition['season']['start_year']}/"
                   f"{str(edition['season']['end_year'])[-2:]}") if edition else ""
    stamp = s.get("date_time")
    day = datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None
    teams = f"{s['home_team']['short_name']} v {s['away_team']['short_name']}"
    return (competition, (s.get("competition_round") or {}).get("name", ""), teams,
            f"{day.day} {day:%b %Y}" if day else "")


def canvas_for(match: Match, title: str, **kwargs: object) -> Canvas:
    """`canvas` at the match's own pitch size, with the sheet's chips unless others are given."""
    kwargs.setdefault("chips", chips(match))
    return canvas(match.pitch_length, match.pitch_width, title, **kwargs)


def scene_canvas(scene: Scene, frame_id: int, title: str, clock: str | None = None,
                 **kwargs: object) -> Canvas:
    """`canvas_for` one frame of a match: the competition, the round and the date as chips, and
    the score bug with each team's shirt, the score at that frame and the match clock, or `clock`
    in its place, a map's span. A scene with no timeline, one read with no events, has no score to
    show: its teams stay a chip."""
    if scene.marks.empty:
        return canvas_for(scene.match, title, **kwargs)
    t = current(kwargs.get("theme"))
    sheet = scene.match.sheet
    kits = match_kits(sheet, style.avoid(t.palette))
    competition, round_, _, day = chips(scene.match)
    score = scene.score(frame_id)
    kwargs.setdefault("chips", (competition, round_, day))
    kwargs.setdefault("bug", {"teams": (sheet["home_team"]["short_name"],
                                        sheet["away_team"]["short_name"]),
                              "score": (score["home"], score["away"]),
                              "clock": clock or scene.clock(frame_id),
                              "kits": (kits["home"].shirt, kits["away"].shirt)})
    return canvas_for(scene.match, title, **kwargs)


def figure(scene: Scene, frame: int | Context, layers: Sequence[Layer], title: str | None = None,
           what: Mapping[str, str] | None = None, legend: bool | str = "auto",
           turf: bool = False, theme: Theme | None = None, legend_rows: int = 1,
           carrier: bool | str = True, tags: bool | str | Collection[int] = False,
           preset: str | presets.Preset | None = None,
           timeline: str | tuple[int, int] | None = "auto",
           origins: bool | str = True, distances: bool | None = None,
           notes: Mapping[str, Sequence[tuple[str, str]]] | None = None,
           who: viz_who.Who = True, ends: str = "both", ball_height: bool = False,
           **kwargs: object) -> Canvas:
    """The standard figure of `layers` at one frame of a match, each drawn by the output types it
    returns, so a layer from any package draws as the package's own do. `frame` is the frame's id,
    or the frame itself, one of the scene's with players moved on it (`trackviz.whatif.move`). The
    figure is the frame's canvas (`scene_canvas`, whose keywords `kwargs` passes on, `size`,
    `window` and `vertical` among them), titled by the first layer unless `title` is given and
    credited by each for what it draws at the frame (`Layer.credit_on`) unless a `caption` is; the
    players in their kits, the carrier ringed, and the ball, its height shown by its shadow and,
    with `ball_height`, written by it above `players.HIGH_M`; then each output, the first layer's at
    full strength and the others' in the theme's muted palette, its keys in the legend under the
    output's heading, else the words `what` gives its layer by name, else the layer's name. The
    legend, "auto", is a band under the pitch where the keys fit `legend_rows` rows of it, and the
    column beside it where they do not or a value per player or per pair lists its table; "side",
    "bottom" or False (none) fix it, a band asked for growing from `legend_rows` up to
    LEGEND_ROWS_MAX. The canvas takes the size the pitch fills more, and a table too wide or too
    long for its column the other size, unless `size` fixes one; a table too long for every size
    lists its first rows, as the table sorts them, and how many it leaves out
    (`furniture.TABLE_MORE`). An upright pitch draws the frame and every output turned
    (`trackviz.viz.turn`), the layers having run on the frame as tracked. The carrier's ring is
    keyed last, "On the ball", on a frame that has a carrier, unless `carrier` is False; "always"
    keys it on any frame, for a sequence of frames that keeps one legend (`trackviz.viz.video`). The
    pitch keeps the marks alone: `tags` puts the words on it, True a layer's word over each player
    and every lane's by its second player, or the lanes' alone as `per_pair.draw` takes it ("edged",
    or a set of ids); off by default, since the legend and the table say them. Two fields are never
    drawn together, since a muted one and another can look alike to a colour-blind reader.

    A value per frame is drawn on the timeline, a strip under the pitch (`trackviz.viz.timeline`):
    `timeline` "window", the 10 s before the frame and the 5 s after it, the curve's span; "half",
    the frame's half, with the goals and a preset's events; a pair of tracked frames of the half,
    first and last, a span of one's own drawn as the window is, a video's passage; None, none;
    "auto" the window where a layer gives a value per frame, the half where a preset is given,
    none otherwise. A figure with a strip takes the column beside the pitch for its legend unless
    `legend` says otherwise. A frame whose id falls between two tracked frames, a moment a video
    draws between them (`trackviz.viz.video.between`), is drawn on the earlier one's clock and
    score, with the strip's rule between the two.
    `preset`, one of the provider's filters by name or itself (`trackviz.presets`), keeps among
    the frame's events of its type only those it selects, for every layer, and is credited in
    the caption.

    `who` is whom the layers are drawn for, each model having run on every player: True every
    player, "home" or "away" one team, a set of player ids one or several, False none. A ring, a
    word and a path go by their player, a lane by either end, or with `ends` "from" or "to" by
    that one alone, and a mark by its team (`trackviz.viz.who`); a field, a value per frame, a
    mark with no team and a layer drawn whole (`Layer.whole`) stay as they are. The tables, the
    words and a map's counts follow the choice, and the legend keeps every key and says the
    choice under `who.DRAWN_FOR`.

    A moved frame is drawn as not real. Each moved player's token is edged in dashes and, with
    `origins`, a dot marks where he really was, joined to him by a dashed line, with a dashed
    arrow for a velocity that was moved too (`trackviz.whatif.origins`, `arrows`). A layer that
    does not recompute is left out of the pitch, the title and the caption. At the foot of the
    legend, which takes the column, NOT_OFFERED lists those layers and what each of the others
    leaves out (`Layer.absent`), and MOVED keys the dashed edge, the dot and the arrow and, with
    `distances`, lists how far each moved player stands from his real spot: None lists it where
    the column has the room left, True insists, False leaves it out. `origins` "always" keys
    MOVED, its edge and its dot, on any frame, a real one too, for a sequence of frames that keeps
    one legend (`trackviz.viz.video.search`). A value per frame is the moved frame's own on the
    drawn frame and the real ones' round it.

    `notes` adds groups of lines over those two, a heading to its (words, value) lines: a model's
    own figures, or a suggestion's objective on the real frame and with it
    (`trackviz.annealing`).

    A map (`trackviz.maps.Map`) covers a span and not the frame, which only says where its span
    lies, so it draws alone or beside maps of the same span, never with a layer of one frame or a
    preset: no player, no ball and no carrier's ring, and its paths run to their ends, past the
    span's last frame too; in the score bug the span's words where the clock stands, and the score
    at its end; each output keyed by its count in a disc where it carries one, what is drawn of it
    under `who`, its keys with no heading, and last the way the team in focus attacks as the pitch
    is drawn; and in the caption what each map counts before the credits."""
    import matplotlib.pyplot as plt
    if not layers:
        raise ValueError("a figure draws one layer or more")
    if legend not in ("auto", "bottom", "side", True, False):
        raise ValueError(f"legend is 'auto', 'bottom', 'side', True or False, not {legend!r}")
    if isinstance(timeline, str) and timeline not in ("auto", *viz_timeline.SPANS):
        raise ValueError(f"timeline is 'auto', None, one of {viz_timeline.SPANS} or a pair of "
                         f"frames, not {timeline!r}")
    for name, value in (("carrier", carrier), ("origins", origins)):
        if value not in (True, False, "always"):
            raise ValueError(f"{name} is True, False or 'always', not {value!r}")
    viz_who.check(scene.match, who, ends)
    t = current(theme)
    chosen = presets.get(preset) if preset is not None else None
    mapped = any(isinstance(lay, Map) for lay in layers)
    if mapped and (chosen or not all(isinstance(lay, Map) for lay in layers)):
        raise ValueError("a map is drawn alone or beside other maps, with no layer of one frame "
                         "and no preset: it reads its own span's events (trackviz.maps)")

    def prepare(c: Context) -> Context:
        return presets.apply(c, chosen) if chosen else c

    given = isinstance(frame, Context)
    if given and frame.match.match_id != scene.match.match_id:
        raise ValueError(f"the frame is match {frame.match.match_id}'s and the scene match "
                         f"{scene.match.match_id}'s")
    ctx = prepare(frame if given else scene.at(frame))
    # a video's moment between two tracked frames reads the earlier one's clock and score
    now = float(ctx.frame["frame_id"])
    frame_id = int(now)
    ran = [(lay, run(lay, ctx)) for lay in layers]
    gone = _absent(ctx, ran, what)
    # a layer the moved frame does not offer is out of the pitch, the title and the caption
    outs = [(lay, out) for lay, out in ran if out or not ctx.moved]
    named = tuple(lay for lay, _ in outs)
    drawn = [o for _, out in outs for o in out]
    if sum(isinstance(o, Surface) for o in drawn) > 1:
        raise ValueError("two fields are never drawn together: leave one layer's field out")
    curves = [lay for lay, out in outs if any(isinstance(o, PerFrame) for o in out)]
    span = timeline if timeline != "auto" else (
        "window" if curves else "half" if chosen else None)
    stretch = _stretch(layers, ctx) if mapped else None
    see = _spanned(ctx) if mapped else ctx
    kits = match_kits(scene.match.sheet, style.avoid(t.palette))
    colours = players.player_colours(see, kits)
    on = "turf" if turf else "stage"
    table = any(isinstance(o, (PerPlayer, PerPair)) and o.table for o in drawn)
    places = ([legend] if legend != "auto" else ["side"] if table or span or ctx.moved
              else ["bottom", "side"])
    size = kwargs.pop("size", None)
    if "caption" not in kwargs:
        credits = [lay.credit_on(ctx) for lay in named] + ([chosen.credit()] if chosen else [])
        said = [lay.definition(ctx) for lay in named] if mapped else []
        kwargs["caption"] = " · ".join(dict.fromkeys(c for c in said + credits if c))
    strip = {}
    if span:
        first, last = viz_timeline.span(scene, frame_id, span)
        series = ({lay.name: viz_timeline.series(scene, lay, first, last, prepare)
                   for lay in curves} if span != "half" else {})
        if ctx.moved:
            for lay, out in outs:
                at = [o.value for o in out if isinstance(o, PerFrame)]
                if at and lay.name in series:
                    series[lay.name].loc[frame_id] = at[0]
        marked = (scene.events.set_index("event_id").loc[
            chosen.select(scene.events), "frame_start"].astype(int).tolist() if chosen else [])
        strip = {"first": first, "last": last, "series": series,
                 "marked": [f for f in marked if first <= f <= last]}
    # a value per frame is keyed only where its curve is drawn, on a window or a span of one's own
    shown = outs if span not in (None, "half") else [
        (lay, tuple(o for o in out if not isinstance(o, PerFrame))) for lay, out in outs]
    fixed, asked, cut = size is not None, size, None
    said = viz_who.words(scene.match, who, ends)
    lines = ({viz_who.DRAWN_FOR: said} if said else {}) | dict(notes or {})
    for place in places:
        rows, tried = legend_rows, set()
        while True:
            try:
                c = scene_canvas(scene, stretch.last if stretch else frame_id,
                                 title or (named or layers)[0].title(ctx),
                                 clock=stretch.words if stretch else None, legend=place,
                                 turf=turf, theme=t, layers=named, legend_rows=rows, size=size,
                                 strip=viz_timeline.STRIP_IN if span else 0.0, **kwargs)
            except ValueError:
                if legend == "auto" and place == "bottom":
                    break                       # a band that leaves the title no room: the column
                raise
            if c.legend:
                c.legend.cut = cut
            try:
                _draw(c, see, shown, kits, colours, what, on, tags, carrier, who, ends,
                      ball_height, mapped)
                if span:
                    _strip(c, scene, now, outs, strip, kits, chosen, span)
                _notes(c, lines, gone)
                if (ctx.moved or origins == "always") and not mapped:
                    _moved(c, ctx, kits, colours, on, origins, distances)
            except furniture.BandFull as e:
                plt.close(c.fig)
                if legend == "auto":
                    break
                if rows >= LEGEND_ROWS_MAX:
                    raise furniture.BandFull(f"the keys take more than {rows} rows of the band "
                                             "under the pitch: give the figure legend='side'"
                                             ) from e
                rows += 1
                continue
            except furniture.TableFull:
                plt.close(c.fig)
                tried.add(tuple(float(v) for v in c.fig.get_size_inches()))
                left = [v for v in SIZES.values() if v not in tried]
                if not fixed and left:
                    size = left[0]
                    continue
                # no size holds the table: on the size the canvas picks first it lists the rows
                # that fit, one fewer each time the keys under it still run past the column, and
                # fails with none left to drop
                if cut is not None and not (c.legend and c.legend.listed):
                    raise
                cut, size = (0 if cut is None else cut + 1), asked
                continue
            except BaseException:
                plt.close(c.fig)
                raise
            return c
    raise AssertionError("the column takes any number of keys")


def _draw(c: Canvas, ctx: Context, outs: Sequence[tuple[Layer, tuple[Output, ...]]],
          kits: Mapping[str, Kit], colours: pd.DataFrame, what: Mapping[str, str] | None,
          on: str, tags: bool | str | Collection[int], carrier: bool | str,
          who: viz_who.Who = True, ends: str = "both", ball_height: bool = False,
          mapped: bool = False) -> None:
    """The players, the ball and each layer's outputs on the canvas, turned as its pitch is, the
    first layer at full strength and the others muted, each kept to `who` (`trackviz.viz.who`)
    unless its layer is drawn whole, its keys those of the whole output; and the carrier's ring
    keyed last, on a frame with a carrier or, with `carrier` "always", on any. A map's figure
    (`mapped`) draws no player, no ball and no ring, and keys last the way the team in focus
    attacks as the pitch is drawn."""
    t, see = c.theme, turn.context(ctx, c.turn)
    with t:
        if not mapped:
            players.draw_players(c.ax, see, colours, t, on)
            players.draw_ball(c.ax, see, t, on, ball_height)
        for i, (lay, out) in enumerate(outs):
            words = _words(lay, what)
            for k, o in enumerate(out):
                if c.legend and c.legend.flow == "down" and (i or k):
                    c.legend.gap()              # each output's keys a group of their own
                kept = o if lay.whole else viz_who.keep(o, ctx, who, ends)
                full = turn.output(o, c.turn)
                _output(c, full if kept is o else turn.output(kept, c.turn), see, kits, colours,
                        t if i == 0 else t.muted(), o.heading or words, on, tags, full, mapped)
        if c.legend and mapped:
            c.legend.gap()
            c.legend.direction(TOWARDS[c.turn])
        elif c.legend and carrier and (carrier == "always"
                                       or players.on_the_ball(see) is not None):
            c.legend.gap()
            c.legend.swatch(t.palette.ink, ON_THE_BALL, "ring", width=players.RING_PT)


def _stretch(layers: Sequence[Layer], ctx: Context) -> Stretch | None:
    """The one span the maps drawn together cover at the context's frame; refused where they
    cover two, since the header names one."""
    spans = {lay.stretch(ctx) for lay in layers}
    if len(spans) > 1:
        raise ValueError("maps drawn together cover one span: give them the same `span`, or "
                         "draw them apart")
    return spans.pop()


def _spanned(ctx: Context) -> Context:
    """The context a map is drawn on: the match's last tracked frame, so every point of a path
    came before it, a run's that ends past the span's last frame too, and every player of the
    match standing nowhere, so whom it is drawn for reads the roster and not one frame."""
    r = ctx.match.roster
    frame = ctx.frame.copy()
    frame["frame_id"] = int(ctx.scene.frames.index.max())
    on = pd.DataFrame({"player_id": r["player_id"].astype(int).to_numpy(),
                       "team": r["team"].to_numpy(), "x": np.nan, "y": np.nan})
    return replace(ctx, frame=frame, players=on)


def _hue(o: Output, kits: Mapping[str, Kit], colours: pd.DataFrame, t: Theme) -> str:
    """The colour an output's count is keyed in: its role's, or in the kits its first mark's or
    path's team's shirt as drawn; the ink where it draws none."""
    if o.style != "kit":
        return t.colour(o.style)
    if isinstance(o, Marks) and o.marks:
        return marks.colours(o, kits, t)[0]
    if isinstance(o, Paths) and not o.points.empty:
        return next(iter(paths.path_colours(o, colours, t).values()))
    return t.palette.ink


def _count(o: Output, whole: Output) -> int:
    """The number an output's disc holds: its own count, or where a choice of whom to draw for
    kept part of its paths or its marks, the paths or the marks it kept."""
    if o is whole or not isinstance(o, (Paths, Marks)):
        return whole.count
    return o.points.groupby(o.keys).ngroups if isinstance(o, Paths) else len(o.marks)


def _words(layer: Layer, what: Mapping[str, str] | None) -> str:
    """A layer in the legend's words: those `what` gives it by name, else its name."""
    return (what or {}).get(layer.name) or layer.name.replace("_", " ").capitalize()


def _absent(ctx: Context, ran: Sequence[tuple[Layer, tuple[Output, ...]]],
            what: Mapping[str, str] | None) -> list[str]:
    """What a moved frame lacks of the layers asked for, in the legend's words: each layer that
    does not recompute, whole, and what each of the others leaves out (`Layer.absent`); nothing
    on a real frame."""
    if not ctx.moved:
        return []
    lacks = [w for lay, _ in ran
             for w in (lay.absent(ctx) if lay.recomputes else (_words(lay, what),))]
    return list(dict.fromkeys(lacks))


def _notes(c: Canvas, notes: Mapping[str, Sequence[tuple[str, str]]] | None,
           gone: Sequence[str]) -> None:
    """The legend's lines with no key: each group of `notes`, a heading over its (words, value)
    lines, and under NOT_OFFERED what a moved frame lacks, `gone`."""
    lg = c.legend
    groups = dict(notes or {}) | ({NOT_OFFERED: [(w, "") for w in gone]} if gone else {})
    if lg is None or not groups:
        return
    with c.theme:
        for heading, lines in groups.items():
            lg.gap()
            lg.heading(heading)
            for words, value in lines:
                lg.note(words, value)


def _moved(c: Canvas, ctx: Context, kits: Mapping[str, Kit], colours: pd.DataFrame, on: str,
           origins: bool | str, distances: bool | None) -> None:
    """A moved frame's own marks and keys. On the pitch, with `origins`, where each moved player
    really was, a dot joined to him by a dashed line, and a moved velocity's dashed arrow
    (`trackviz.whatif.origins`, `arrows`), turned as the pitch is. In the legend, last, under
    MOVED: the dashed edge of a moved token, the dot, the arrow and, down the column, how far
    each one stands from his real spot, the furthest first; `distances` None lists them where the
    column has the room left, True always and False never. `origins` "always" keys the dot on a
    frame with none, a real one too."""
    t, lg = c.theme, c.legend
    see = turn.context(ctx, c.turn)
    spots, runs = whatif.origins(ctx), whatif.arrows(ctx)
    with t:
        if origins and spots.marks:
            marks.draw(c.ax, turn.output(spots, c.turn), see, kits, t, on)
        if not runs.points.empty:
            paths.draw(c.ax, turn.output(runs, c.turn), see, colours, t, on)
        if lg is None:
            return
        lg.gap()
        lg.heading(MOVED)
        lg.swatch(t.palette.ink, MOVED_KEYS["token"], "ring", dashed=True,
                  width=players.MOVED_PT)
        if origins and (spots.marks or origins == "always"):
            lg.swatch(t.palette.ink, MOVED_KEYS["origin"], "dot")
        if not runs.points.empty:
            lg.arrow(t.palette.ink, f"{MOVED_KEYS['velocity']}, {paths.ARROW_S:g} s of travel",
                     real=False)
        far = whatif.displacement(ctx)["metres"].sort_values(ascending=False, kind="stable")
        tall = (furniture.TABLE_HEAD + len(far)) * furniture.ROW * t.size
        if lg.flow != "down" or far.empty or distances is False or (
                distances is None and tall > lg.y):
            return
        shirts = colours.set_index("player_id")
        numbers = ctx.match.roster.set_index("player_id")["jersey_number"]
        lg.table([MOVED_KEYS["metres"]],
                 [(*shirts.loc[pid, ["shirt", "number"]], str(int(numbers[pid])), [f"{m:.1f}"],
                   [False]) for pid, m in far.items()],
                 players.TOKEN_M * pitch.points_per_metre(c.ax))


def _output(c: Canvas, o: Output, ctx: Context, kits: Mapping[str, Kit], colours: pd.DataFrame,
            t: Theme, words: str, on: str, tags: bool | str | Collection[int] = False,
            full: Output | None = None, mapped: bool = False) -> None:
    """One output on the canvas's pitch, by its type, and its keys under `words`; `tags` is
    which lanes carry their words on the pitch (`per_pair.draw`). `full` is the output before a
    choice of whom to draw for kept part of it (`trackviz.viz.who`), whose keys the legend keeps;
    `o` itself when None. A ring's keys need no `full`: the choice keeps its top. An output with
    a count is keyed first by it, a disc in its colour holding the number before `words`, which
    stands for a path's or a mark's own key, and where the choice kept part of its paths or its
    marks, how many it kept; a map's (`mapped`) keys take no heading and its paths run to their
    ends, since no token stands on them."""
    lg = c.legend
    side = lg is not None and lg.flow == "down"
    whole = o if full is None else full
    counted = lg is not None and whole.count is not None
    if counted:
        lg.disc(_hue(whole, kits, colours, t), str(_count(o, whole)), words)
    if isinstance(o, Surface):
        surface.draw(c.ax, o, ctx, kits, t, on)
        if lg:
            surface.key(lg, o, ctx, kits, "" if counted else words, t, on, ax=c.ax)
    elif isinstance(o, PerPlayer):
        # a word over a player repeats what the legend or the table says: drawn only when asked
        if tags is True or not per_player.worded(o):
            per_player.draw(c.ax, o, ctx, t, on)
        if lg and o.table and side:
            per_player.panel(lg, o, c.ax, ctx, colours, words, theme=t)
        elif lg:
            per_player.key(lg, o, words, t, c.ax, ctx, per_player.samples(o, ctx))
    elif isinstance(o, PerPair):
        per_pair.draw(c.ax, o, ctx, t, tags, surface=on)
        edged = per_pair.edges(whole, ctx)
        if lg and o.table and side:
            per_pair.panel(lg, o, c.ax, ctx, colours, words, theme=t, edged=edged)
        elif lg and (o.key or edged):
            per_pair.key(lg, o, c.ax, words, dict(o.key), edged, t)
    elif isinstance(o, Marks):
        marks.draw(c.ax, o, ctx, kits, t, on)
        if lg and whole.marks and not counted:
            marks.key(lg, whole, ctx, kits, words, t, on, heading=not mapped)
    elif isinstance(o, Paths):
        paths.draw(c.ax, o, ctx, colours, t, on, token=0.0 if mapped else players.TOKEN_M)
        if lg and not whole.points.empty and not counted:
            if mapped:
                lg.comet(t.palette.ink if o.style == "kit" else t.colour(o.style), words,
                         bold=o.bold)
            else:
                _comets(lg, whole, ctx, t, words)
    elif isinstance(o, PerFrame) and lg:
        viz_timeline.key(lg, o, words, t)


def _strip(c: Canvas, scene: Scene, now: float,
           outs: Sequence[tuple[Layer, tuple[Output, ...]]], strip: dict,
           kits: Mapping[str, Kit], chosen: presets.Preset | None,
           span: str | tuple[int, int]) -> None:
    """The timeline in the canvas's strip at the moment `now`: each value per frame a curve, the
    first layer's at full strength and the others muted; then its own keys, a preset's marks
    where the strip shows any and, over a half, the goals."""
    t = c.theme
    curves = [(o, strip["series"][lay.name], t if i == 0 else t.muted())
              for i, (lay, out) in enumerate(outs) for o in out
              if isinstance(o, PerFrame) and lay.name in strip["series"]]
    with t:
        viz_timeline.draw(c.fig, c.strip, scene, now, strip["first"], strip["last"], curves,
                          kits, strip["marked"], goals=span == "half", theme=t)
        words = chosen.words if chosen and strip["marked"] else None
        if c.legend and (span == "half" or words):
            c.legend.gap()
            viz_timeline.keys(c.legend, words, span == "half", t,
                              "The half" if span == "half" else "On the timeline")


def _comets(lg: furniture.Legend, o: Paths, ctx: Context, t: Theme, words: str) -> None:
    """A path's keys: one comet in `words` for a path that runs only before the frame or only
    after it and carries its own heading, as an off-ball run's parts do; else, under `words`, the
    comet of what came before, the faded one of what came next, and the velocity's arrow, those
    the path draws."""
    now = int(ctx.frame["frame_id"])
    f = o.points["frame_id"]
    before, after = bool((f < now).any()), bool((f > now).any())
    ink = t.palette.ink if o.style == "kit" else t.colour(o.style)
    if o.heading and before != after:
        lg.comet(ink, words, ahead=after, bold=o.bold)
        return
    lg.heading(words)
    if before:
        lg.comet(ink, "So far", bold=o.bold)
    if after:
        lg.comet(ink, "Next", ahead=True, bold=o.bold)
    if {"vx", "vy"} <= set(o.points.columns):
        at = o.points[f == now]
        if np.isfinite(at[["vx", "vy"]].to_numpy(float)).all(axis=1).any():
            lg.arrow(ink, f"Velocity, {paths.ARROW_S:g} s of travel", layer=t)
