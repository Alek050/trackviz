"""The furniture around the pitch: the header (an optional crest, the title on as many even lines
as fit short of the logo, the chips, the score bug and the logo), the legend, in a band under the
pitch or a column beside it, and the footer (the caption on as many even lines as fit short of the
credit, and the credit), laid out in inches so a figure reads the same at any dpi; and on the
pitch, in metres, the tags a layer's words are drawn as.

Sizes follow the viewer's header (trackviz/viewer/page.html, .head, .chip and .bug): a
chip is its text with 5 px above and below and 10 px either side on 11 px text, chips 6 px apart,
the title 8 px above them on a 13 px body, and the logo 1.5 times the title's size (36 px against
24). A skillcorner chip cuts its top-right corner at 45 degrees by CHAMFER of its height, as the
provider's own chips are cut. The ball is drawn as a Telstar.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .. import style
from .theme import Theme, cropped, ink_rows, ink_span

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure
    from matplotlib.path import Path
    from matplotlib.transforms import Transform

# the viewer's chip in its own pixels: text, padding above and below, padding either side, gap
CHIP_TEXT, CHIP_PAD_Y, CHIP_PAD_X, CHIP_GAP = 11, 5, 10, 6
TITLE_GAP = 8 / 13          # the title's gap to the chips, in bodies
TITLE_LEADING = 1.2         # a wrapped title's or caption's baselines apart, in its size, by eye
LOGO_SCALE = 36 / 24        # the logo's height against the title's size
CHAMFER = 0.15              # a skillcorner chip's cut corner, of its height, read off their figure
TAG_PAD = (7 / CHIP_TEXT, 4 / CHIP_TEXT)   # the viewer's tag, either side and above and below
TAG_INKS = ("#000000", "#ffffff")          # a tag's text: 4.70:1 at the least on any meaning
# where a tag tries to sit round what it names, in order: above, below, right, left, the corners;
# how many steps out it may go where those are taken, a tag's height each, and the width in metres
# of the leader that then ties it to what it names, a pitch line's
SPOTS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1))
STEPS, LEADER_M = 3, 0.12
ROW = 2.0                   # a legend row, in bodies, set by eye
# across the band under the pitch, in bodies, set by eye: a heading to its keys, one row of the
# band to the next, one key to the next and one group to the next; and a colour bar's length
HEAD_GAP, ROW_GAP, KEY_GAP, GROUP_GAP, RAMP_W = 0.5, 0.8, 1.6, 3.2, 10.0
# a table down the column, set by eye: one column to the next, in bodies, its header's row, in
# rows, and the weight of a cell in bold, the text face's semibold that ships; and the most of its
# row a token takes, since in a window of the pitch the pitch's own token outgrows the row
TABLE_GAP, TABLE_HEAD, TABLE_BOLD, TABLE_TOKEN = 1.5, 0.8, 600, 0.9
TABLE_MORE = "{n} more not listed"
# a key's disc, in bodies, as tall as a row leaves room for, and the room either side of a number
# too wide for it, which turns it into a pill (set by eye)
DISC, DISC_PAD = 1.7, 0.25
# the ways a direction's chevrons point, as the pitch is drawn
DIRECTIONS = ("right", "left", "up", "down")
# the viewer's score bug, in its pixels against the chips' 11 px text: 8 px between its pieces,
# kit bars 6 by 16, corners rounded 6, letters spaced 0.04 em (page.html, .bug)
BUG_GAP, BUG_KIT, BUG_RADIUS, BUG_TRACKING = 8, (6, 16), 6, 0.04
# a regular five-pointed star's inner radius against its outer, sin 18° / sin 54°; and the outer
# radius of the star as large in area as a disc of radius 1, whose area is 5 r² k sin 36°
STAR_INNER = float(np.sin(np.radians(18)) / np.sin(np.radians(54)))
STAR_AREA = float(np.sqrt(np.pi / (5 * STAR_INNER * np.sin(np.radians(36)))))


def tracked(text: str, kw: dict, tracking: float) -> tuple[Path, float]:
    """`text` as one vector path in points, baseline at 0, set in the font `kw` describes with
    `tracking` em added between letters, and its advance width in points. matplotlib's text has no
    letter spacing, so each glyph is placed by the font's own advance."""
    from matplotlib.font_manager import FontProperties, findfont, get_font
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath
    prop = FontProperties(family=kw["family"], weight=kw["weight"], style=kw["style"])
    face = get_font(findfont(prop))
    face.set_size(kw["size"], 72)
    # read before any TextPath, which sets a size of its own on the same face where the family
    # is one alone, matplotlib caching a face by its files
    advance = {ch: face.load_char(ord(ch)).linearHoriAdvance / 65536 for ch in set(text)}
    x, parts = 0.0, []
    for ch in text:
        if not ch.isspace():
            parts.append(TextPath((x, 0), ch, size=kw["size"], prop=prop))
        x += advance[ch] + tracking * kw["size"]
    return Path.make_compound_path(*parts), x - tracking * kw["size"]


def tabular(text: str, kw: dict) -> tuple[Path, float]:
    """`text` as one vector path in points, baseline at 0, each digit centred in the advance of
    the font's widest, the tabular figures a table's columns ask for (Muth 2022, "lining and
    tabular"): Inter's own are proportional, nine advances for ten digits, and matplotlib does
    not apply a font's tnum feature when it draws. Other characters keep their own advance.
    Returns the path and its advance width in points."""
    from matplotlib.font_manager import FontProperties, findfont, get_font
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath
    prop = FontProperties(family=kw["family"], weight=kw["weight"],
                          style=kw.get("style", "normal"))
    face = get_font(findfont(prop))
    face.set_size(kw["size"], 72)
    advance = {ch: face.load_char(ord(ch)).linearHoriAdvance / 65536
               for ch in set(text) | set("0123456789")}
    figure = max(advance[d] for d in "0123456789")
    x, parts = 0.0, []
    for ch in text:
        width = figure if ch.isdigit() else advance[ch]
        if not ch.isspace():
            parts.append(TextPath((x + (width - advance[ch]) / 2, 0), ch, size=kw["size"],
                                  prop=prop))
        x += width
    return Path.make_compound_path(*parts), x


@lru_cache(maxsize=256)
def centred(text: str, face: tuple[tuple[str, ...], int]) -> Path:
    """`text` set one em high as a vector path whose ink is centred on the origin, so a number
    sits in the middle of its token whatever its digits: matplotlib's text box carries descender
    room no digit uses and sets the ink off its centre."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath
    path = TextPath((0, 0), text, size=1.0, prop=FontProperties(family=list(face[0]),
                                                                  weight=face[1]))
    ink = path.get_extents()
    return Path(path.vertices - [(ink.x0 + ink.x1) / 2, (ink.y0 + ink.y1) / 2], path.codes)


def _inches(fig: Figure) -> Transform:
    """The transform that takes points measured from the figure's lower-left corner."""
    from matplotlib.transforms import Affine2D
    return Affine2D().scale(1 / 72) + fig.dpi_scale_trans


def _box(fig: Figure, x: float, y: float, w: float, h: float, theme: Theme,
          radius: float | None = None) -> None:
    """A chip's box, its left edge at `x` and its middle at `y`, in points: the theme's pill or
    cut corner, or rounded by `radius` points on a pill theme."""
    from matplotlib.patches import FancyBboxPatch, Polygon
    to = _inches(fig)
    if theme.chip == "pill":
        r = h / 2 if radius is None else radius
        box = FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                             transform=to, facecolor=theme.palette.chip, edgecolor="none",
                             zorder=3)
    else:
        c = CHAMFER * h
        box = Polygon([(x, y - h / 2), (x + w, y - h / 2), (x + w, y + h / 2 - c),
                       (x + w - c, y + h / 2), (x, y + h / 2)], closed=True, transform=to,
                      facecolor=theme.palette.chip, edgecolor="none", zorder=3)
    fig.add_artist(box)


def _label(fig: Figure, x: float, y: float, text: str, kw: dict, tracking: float,
           colour: str | None = None) -> float:
    """`text` tracked by `tracking` em from `x`, its capitals' middle on `y`, in points, so pieces
    of one row share a baseline whatever their letters. Returns its advance."""
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    path, advance = tracked(text, kw, tracking)
    cap = ink("H", kw)[3]
    fig.add_artist(PathPatch(path, transform=Affine2D().translate(x, y - cap / 2) + _inches(fig),
                             facecolor=colour or kw["color"], edgecolor="none", zorder=4))
    return advance


def chip_width(text: str, theme: Theme) -> float:
    """A chip's width in points: its tracked text and the padding either side."""
    kw = theme.font("chip")
    s = theme.text("chip", text)
    return tracked(s, kw, style.TYPE["chip"].tracking)[1] + 2 * CHIP_PAD_X * kw["size"] / CHIP_TEXT


def chip(fig: Figure, x: float, y: float, text: str, theme: Theme,
         width: float | None = None) -> float:
    """One chip with its left edge at `x` and its middle at `y`, in points from the figure's
    lower-left corner, as wide as its text and padding or, given a wider `width`, that wide with
    its text in the middle. Returns its right edge."""
    kw, track = theme.font("chip"), style.TYPE["chip"].tracking
    s = theme.text("chip", text)
    unit = kw["size"] / CHIP_TEXT
    h = (CHIP_TEXT + 2 * CHIP_PAD_Y) * unit
    w = max(width or 0.0, chip_width(text, theme))
    _box(fig, x, y, w, h, theme)
    _label(fig, x + (w - tracked(s, kw, track)[1]) / 2, y, s, kw, track)
    return x + w


def tag(ax: Axes, x: float, y: float, text: str, colour: str, theme: Theme, em: float,
        zorder: float = 7.5, middle: bool = False, angle: float = 0.0) -> list:
    """A layer's word as the viewer tags it (page.html, .tag): a box of `colour` with the
    viewer's corners and padding (4 and 7 px on 11 px text), and on it the text as written, so a
    unit keeps its case, in the label's face, `em` high, in black or white, whichever reads best on
    `colour` (TAG_INKS: the greys 950 and 25 leave the skillcorner preset's red under WCAG 1.4.3's
    4.5:1).
    Centred on `x` with its bottom on `y`, or with `middle` its middle, in `ax`'s data units, which
    are the same along x and y; `angle` turns it about that point, in degrees anticlockwise.
    Returns its artists, the box first."""
    from matplotlib.patches import FancyBboxPatch, PathPatch
    from matplotlib.transforms import Affine2D
    kw = theme.font("label") | {"size": 1.0}
    path, advance = tracked(theme.text("label", text), kw, style.TYPE["label"].tracking)
    cap = ink("H", kw)[3]
    pad_x, pad_y = TAG_PAD
    w, h = (advance + 2 * pad_x) * em, (1 + 2 * pad_y) * em
    bottom = y - h / 2 if middle else y
    turn = Affine2D().rotate_deg_around(x, y, angle) + ax.transData
    box = FancyBboxPatch((x - w / 2, bottom), w, h, facecolor=colour, edgecolor="none",
                         zorder=zorder, boxstyle=f"round,pad=0,rounding_size={pad_y * em}",
                         transform=turn)
    words = PathPatch(path, edgecolor="none", zorder=zorder + 0.01,
                      facecolor=max(TAG_INKS, key=lambda i: style.contrast(colour, i)),
                      transform=Affine2D().scale(em).translate(x - advance * em / 2,
                                                                bottom + (h - cap * em) / 2)
                      + turn)
    return [ax.add_patch(box), ax.add_patch(words)]


def tag_size(text: str, theme: Theme, em: float) -> tuple[float, float]:
    """A tag's width and height in data units, its letters `em` high (`tag`)."""
    kw = theme.font("label") | {"size": 1.0}
    advance = tracked(theme.text("label", text), kw, style.TYPE["label"].tracking)[1]
    return (advance + 2 * TAG_PAD[0]) * em, (1 + 2 * TAG_PAD[1]) * em


def tags(ax: Axes, anchors: np.ndarray, texts: Sequence[str], colour: str | Sequence[str],
         theme: Theme, em: float, clear: float, discs: np.ndarray, disc_r: float,
         lines: Sequence[tuple[np.ndarray, np.ndarray]] = (), zorder: float = 7.5) -> list:
    """Tags for `texts` by their `anchors`, (n, 2) in `ax`'s data units, in `colour`, one for all
    or one per text, set in the order given so the first take the best spots: each on the first of
    SPOTS, its nearest edge or corner `clear` out from its anchor, that stays inside `ax`'s limits
    and off the tags set before it and the discs of radius `disc_r` round `discs`, crossing as
    little of the segments `lines` as it can; where all are taken, the same spots up to STEPS - 1
    of its heights further out, a leader LEADER_M wide from the anchor's disc to the tag; where
    none is free, the one that covers least. Returns the artists, each tag's leader before it."""
    from matplotlib.patches import Polygon
    (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    marks = (np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / em) + 1))
                             for a, b in lines]) if len(lines) else np.empty((0, 2)))
    discs = np.asarray(discs, float).reshape(-1, 2)
    colours = [colour] * len(texts) if isinstance(colour, str) else list(colour)
    placed: list[tuple[float, float, float, float]] = []
    arts = []
    for anchor, text, colour in zip(np.asarray(anchors, float).reshape(-1, 2), texts, colours):
        w, h = tag_size(text, theme, em)
        half = np.array([w / 2, h / 2])
        best = None
        for step in range(STEPS):
            for i, (sx, sy) in enumerate(SPOTS):
                reach = clear + step * h
                k = reach / np.sqrt(2) if sx and sy else reach
                c = anchor + (sx * (k + w / 2), sy * (k + h / 2))
                out = bool(c[0] - half[0] < x0 or c[0] + half[0] > x1 or c[1] - half[1] < y0
                           or c[1] + half[1] > y1)
                hits = sum(abs(c[0] - px) < (w + pw) / 2 and abs(c[1] - py) < (h + ph) / 2
                           for px, py, pw, ph in placed)
                gap = np.maximum(np.abs(discs - c) - half, 0)
                hits += int(((gap ** 2).sum(1) < disc_r ** 2).sum())
                crossed = int((np.abs(marks - c) < half).all(1).sum())
                if best is None or (out, hits, step, crossed, i) < best[0]:
                    best = ((out, hits, step, crossed, i), c)
        (_, _, step, _, _), c = best
        placed.append((c[0], c[1], w, h))
        if step:
            end = np.clip(anchor, c - half, c + half)
            u = (end - anchor) / np.hypot(*(end - anchor))
            start, n = anchor + u * disc_r, np.array([-u[1], u[0]]) * LEADER_M / 2
            arts.append(ax.add_patch(Polygon([start + n, end + n, end - n, start - n],
                                             closed=True, facecolor=colour, edgecolor="none",
                                             zorder=zorder - 0.01)))
        arts += tag(ax, c[0], c[1], text, colour, theme, em, zorder, middle=True)
    return arts


def _bug_pieces(teams: tuple[str, str], score: tuple[int, int], clock: str,
                kits: tuple[str, str], theme: Theme) -> tuple[list, list, float]:
    """The score bug's pieces in order, each one's width in points, and its natural width."""
    kw = theme.font("chip")
    unit = kw["size"] / CHIP_TEXT
    pieces = [("kit", kits[0]), ("text", teams[0]), ("text", f"{score[0]}–{score[1]}"),
              ("text", teams[1]), ("kit", kits[1]), ("rule", None), ("text", clock)]
    widths = [BUG_KIT[0] * unit if k == "kit" else 0.0 if k == "rule"
              else tracked(v, kw, BUG_TRACKING)[1] for k, v in pieces]
    natural = sum(widths) + BUG_GAP * unit * (len(pieces) - 1) + 2 * CHIP_PAD_X * unit
    return pieces, widths, natural


def scorebug_width(teams: tuple[str, str], score: tuple[int, int], clock: str,
                   kits: tuple[str, str], theme: Theme) -> float:
    """The score bug's natural width in points, its pieces BUG_GAP apart."""
    return _bug_pieces(teams, score, clock, kits, theme)[2]


def scorebug(fig: Figure, x: float, y: float, teams: tuple[str, str], score: tuple[int, int],
             clock: str, kits: tuple[str, str], theme: Theme, width: float | None = None) -> float:
    """The viewer's score bug: each team's kit bar, the home team, the score, the away team, its
    kit bar, a rule and the clock, as tall as a chip, its left edge at `x` and its middle at `y`,
    in points; given a wider `width`, that wide with the room shared out between its pieces.
    Returns its right edge."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    kw = theme.font("chip")
    unit = kw["size"] / CHIP_TEXT
    pieces, widths, natural = _bug_pieces(teams, score, clock, kits, theme)
    w = max(width or 0.0, natural)
    h, track = (CHIP_TEXT + 2 * CHIP_PAD_Y) * unit, BUG_TRACKING
    gap = BUG_GAP * unit + (w - natural) / (len(pieces) - 1)
    bar_w, bar_h = BUG_KIT[0] * unit, BUG_KIT[1] * unit
    _box(fig, x, y, w, h, theme, radius=BUG_RADIUS * unit)
    to = _inches(fig)
    at = x + CHIP_PAD_X * unit
    for (kind, value), width in zip(pieces, widths):
        if kind == "kit":
            fig.add_artist(FancyBboxPatch((at, y - bar_h / 2), bar_w, bar_h, transform=to,
                                          boxstyle=f"round,pad=0,rounding_size={2 * unit}",
                                          facecolor=value, zorder=4,
                                          edgecolor=style.casing(value, theme.palette.chip)
                                          or "none", lw=0.6))
        elif kind == "rule":
            fig.add_artist(Rectangle((at, y - h / 2 + CHIP_PAD_Y * unit), 0.5,
                                     h - 2 * CHIP_PAD_Y * unit, transform=to, zorder=4,
                                     facecolor=theme.palette.mute, edgecolor="none"))
        else:
            _label(fig, at, y, value, kw, track)
        at += width + gap
    return x + w


def ink(text: str, kw: dict) -> tuple[float, float, float, float]:
    """Where `text` set in `kw` puts ink, in points from its origin on the baseline: (left, bottom,
    right, top). matplotlib places a text's box, which carries the first glyph's side bearing and
    room for accents and descenders, so anything aligned by its box is off by those. Measured once
    per text and face: wrapping a title measures the same words over and over, in both sizes."""
    family = kw["family"]
    return _ink(text, tuple(family) if isinstance(family, (list, tuple)) else family,
                kw["weight"], kw.get("style", "normal"), float(kw["size"]))


@lru_cache(maxsize=8192)
def _ink(text: str, family: tuple[str, ...] | str, weight: int | str, style: str,
         size: float) -> tuple[float, float, float, float]:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    e = TextPath((0, 0), text, size=size, prop=FontProperties(
        family=list(family) if isinstance(family, tuple) else family, weight=weight,
        style=style)).get_extents()
    return float(e.x0), float(e.y0), float(e.x1), float(e.y1)


def place(fig: Figure, x: float, y: float, text: str, kw: dict, align: str = "left") -> None:
    """`text` with its ink's left (or right, with `align="right"`) edge at `x` and its baseline at
    `y`, both in points from the figure's lower-left corner."""
    x0, _, x1, _ = ink(text, kw)
    fw, fh = fig.get_size_inches() * 72
    fig.text((x - (x0 if align == "left" else x1)) / fw, y / fh, text, ha="left",
             va="baseline", **kw)


def metrics(theme: Theme, rows: int = 1, lines: int = 1) -> dict[str, float]:
    """The header's vertical measures in points: the title's cap height, descent and leading, the
    gap to the chips, a chip's height, the gap between two rows of chips, and the whole block with
    a title of `lines` lines and `rows` rows of chips."""
    title = theme.font("title")
    _, desc, _, cap = ink("Hg", title)
    unit = theme.font("chip")["size"] / CHIP_TEXT
    chip_h, between = (CHIP_TEXT + 2 * CHIP_PAD_Y) * unit, CHIP_GAP * unit
    gap, lead = TITLE_GAP * theme.size, TITLE_LEADING * title["size"]
    return {"cap": cap, "descent": -desc, "lead": lead, "gap": gap, "chip": chip_h,
            "between": between, "block": cap - desc + (lines - 1) * lead + gap + rows * chip_h
            + (rows - 1) * between}


def wrap(text: str, kw: dict, width: float) -> list[str]:
    """`text` broken at its spaces into the fewest lines whose ink is at most `width` points wide
    in the type `kw`, as even as that many lines can be: the narrowest width that keeps the count,
    found by bisection. A word wider than `width` stands on a line of its own."""
    def span(s: str) -> float:
        x0, _, x1, _ = ink(s, kw)
        return x1 - x0

    def fill(limit: float) -> list[str]:
        lines: list[str] = []
        for word in text.split():
            if lines and span(f"{lines[-1]} {word}") <= limit:
                lines[-1] = f"{lines[-1]} {word}"
            else:
                lines.append(word)
        return lines or [text]

    count, lo, hi = len(fill(width)), 0.0, width
    if count == 1:
        return fill(width)
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(fill(mid)) <= count else (mid, hi)
    return fill(hi)


def logo_left(theme: Theme, right: float, start: float | None = None) -> float:
    """Where the theme's logo starts, in points: its ink's left edge on `start` (inches), as far
    as it fits before `right`, else the logo ending on `right`; `right` when there is none."""
    logo = theme.logo_image()
    if logo is None:
        return right * 72
    per_px = LOGO_SCALE * theme.font("title")["size"] / ink_rows(logo)
    end = right * 72 - per_px * logo.shape[1]
    return end if start is None else min(start * 72 - per_px * ink_span(logo, across=True)[0], end)


def title_room(theme: Theme, left: float, right: float, rows: int = 1, lines: int = 1,
               crest: str | None = None, start: float | None = None) -> float:
    """The width in points a header from `left` to `right` (inches) leaves its title: from where
    the title starts, past the crest and the two gaps after it, to two gaps short of where the
    logo starts (`logo_left`)."""
    m = metrics(theme, rows, lines)
    room = logo_left(theme, right, start) - left * 72 - 2 * m["gap"]
    if crest is not None:
        img = cropped(str(crest))
        room -= img.shape[1] * m["block"] / img.shape[0] + 2 * m["gap"]
    return room


def header(fig: Figure, left: float, top: float, right: float, title: str,
           chips: tuple[str, ...], theme: Theme, crest: str | None = None,
           bug: dict | None = None, start: float | None = None) -> float:
    """The header, its ink between `left` and `right` and its top at `top`, all in inches: an
    optional crest on the left as tall as the block, the title with its capitals' top on `top`,
    one line per line of `title` ("\\n" between them), the chips under it, the score bug if one is
    given (`scorebug`'s keywords) on a row of its own under the chips so the whole header reads at
    a glance, and the theme's logo in the top right corner, its ink's top on the title's capitals'
    top, starting on `start` where given, a side legend's left edge, else ending on `right`
    (`logo_left`). Returns the block's bottom, in inches."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    lines = title.split("\n")
    m = metrics(theme, header_rows(chips, bug), len(lines))
    fw, fh = fig.get_size_inches()
    top_pt, x = top * 72, left * 72
    middle = top_pt - m["block"] / 2

    def image(img: np.ndarray, height_pt: float, x_pt: float, align: float,
              y_pt: float = middle, valign: float = 0.5) -> float:
        # OffsetImage draws an image pixel `zoom` points wide, whatever the dpi
        art = AnnotationBbox(OffsetImage(img, zoom=height_pt / img.shape[0]),
                             (x_pt / 72 / fw, y_pt / 72 / fh), xycoords="figure fraction",
                             box_alignment=(align, valign), frameon=False, pad=0)
        art.set_clip_on(False)
        fig.add_artist(art)
        return img.shape[1] * height_pt / img.shape[0]

    if crest is not None:
        x += image(cropped(str(crest)), m["block"], x, 0.0) + m["gap"] * 2
    for i, line in enumerate(lines):
        place(fig, x, top_pt - m["cap"] - i * m["lead"], line, theme.font("title"))
    y = (top_pt - m["cap"] - (len(lines) - 1) * m["lead"] - m["descent"] - m["gap"]
         - m["chip"] / 2)
    # the chips' row and the bug's under it take one width, the narrower stretched to the wider
    row_x, span, extra = x, None, 0.0
    if chips and bug:
        natural = sum(chip_width(c, theme) for c in chips) + m["between"] * (len(chips) - 1)
        span = max(natural, scorebug_width(theme=theme, **bug))
        extra = (span - natural) / len(chips)
    for c in chips:
        x = chip(fig, x, y, c, theme, width=chip_width(c, theme) + extra) + m["between"]
    if bug:
        scorebug(fig, row_x, y - (m["chip"] + m["between"] if chips else 0.0), theme=theme,
                 width=span, **bug)
    logo = theme.logo_image()
    if logo is not None:
        # its ink LOGO_SCALE times the title, a glow round it drawn beyond that
        per_px = LOGO_SCALE * theme.font("title")["size"] / ink_rows(logo)
        image(logo, per_px * logo.shape[0], logo_left(theme, right, start), 0.0,
              top_pt + per_px * ink_span(logo)[0], 1.0)
    return (top_pt - m["block"]) / 72


def header_rows(chips: tuple[str, ...], bug: dict | None) -> int:
    """How many rows of chips a header takes: the chips, and the score bug on its own under them."""
    return 2 if chips and bug else 1


def _credit_left(theme: Theme, right: float, start: float | None) -> float:
    """Where the credit's ink starts, in points: on `start` (inches), as far as it fits before
    `right`, else ending on `right`."""
    x0, _, x1, _ = ink(theme.credit, theme.font("caption"))
    end = right * 72 - (x1 - x0)
    return end if start is None else min(start * 72, end)


def caption_room(theme: Theme, left: float, right: float, start: float | None = None) -> float:
    """The width in points a footer from `left` to `right` (inches) leaves its caption: to two
    gaps short of where the credit starts (`footer`)."""
    if not theme.credit:
        return (right - left) * 72
    return _credit_left(theme, right, start) - left * 72 - 2 * metrics(theme)["gap"]


def footer(fig: Figure, left: float, baseline: float, right: float, theme: Theme,
           caption: str = "", start: float | None = None) -> None:
    """The footer, in inches: the caption's ink from `left`, what the figure shows and how, one
    line per line of `caption` ("\\n" between them), its last on `baseline`; and the credit's ink
    on that baseline, starting on `start` where given, a side legend's left edge, else ending on
    `right`, both in the caption's type; either is left out when empty."""
    kw = theme.font("caption")
    lead = TITLE_LEADING * kw["size"]
    for i, line in enumerate(reversed(caption.split("\n") if caption else [])):
        place(fig, left * 72, baseline * 72 + i * lead, line, kw)
    if theme.credit:
        place(fig, _credit_left(theme, right, start), baseline * 72, theme.credit, kw)


class Cell(NamedTuple):
    """A table's cell as the legend drew it, one vector path: its text, its ink's right edge and
    its baseline in the legend's points, and whether it is bold."""

    text: str
    right: float
    baseline: float
    bold: bool


class BandFull(ValueError):
    """The band under the pitch has no room for another key: its canvas needs more legend_rows."""


class TableFull(ValueError):
    """A table is wider or taller than the column beside the pitch, or its keys run past its foot:
    the other size's column, or fewer columns, rows or keys."""


class Legend:
    """The legend: keys and their words, in the order layers add them, inside `box` (inches).

    `flow` "across" is the band under the pitch: groups in a row from its left edge, each group's
    heading over its first key and each key with its words beside it, the row wrapping onto the
    band's next one; "down" is a column beside the pitch, a row each. A key is drawn the same in
    both, so a figure reads the same whichever holds its legend."""

    def __init__(self, fig: Figure, box: tuple[float, float, float, float], theme: Theme,
                 flow: str = "down") -> None:
        if flow not in ("down", "across"):
            raise ValueError(f"a legend flows 'down' or 'across', not {flow!r}")
        self.theme, self.flow = theme, flow
        self.ax: Axes = fig.add_axes([box[0] / fig.get_figwidth(), box[1] / fig.get_figheight(),
                                      box[2] / fig.get_figwidth(), box[3] / fig.get_figheight()])
        self.ax.set_axis_off()
        self.height_pt = box[3] * 72
        self.width_pt = box[2] * 72
        self.ax.set_xlim(0, self.width_pt)
        self.ax.set_ylim(0, self.height_pt)
        self.y = self.height_pt
        self.key_w = 3 * theme.size
        self.cells: list[Cell] = []         # what `table` drew, cell by cell
        # None: a table too long fails; n: it lists the rows that fit, n fewer, and how many are
        # left out (`canvas.figure` asks once no size holds the whole table); `listed` what it did
        self.cut: int | None = None
        self.listed: int | None = None
        # across: where the next key starts, the band's row, and the group's heading, where it
        # starts and how many keys it has
        self.x, self.line, self.group, self._head_x, self.keys = 0.0, 0, None, 0.0, 0

    @staticmethod
    def band(theme: Theme, rows: int = 1) -> float:
        """The height in inches of an "across" legend of `rows` rows: each a heading and a key."""
        size = theme.size
        row = ink("H", theme.font("label"))[3] + HEAD_GAP * size + ROW * size
        return (rows * row + (rows - 1) * ROW_GAP * size) / 72

    def _row(self, rows: float = 1.0) -> float:
        """The middle of the column's next row, `rows` rows tall, in points from the bottom."""
        self.y -= ROW * self.theme.size * rows
        return self.y + ROW * self.theme.size * rows / 2

    def _top(self) -> float:
        """Across: the capitals' top of the headings on the band's current row, in points."""
        size = self.theme.size
        row = ink("H", self.theme.font("label"))[3] + HEAD_GAP * size + ROW * size
        return self.height_pt - self.line * (row + ROW_GAP * size)

    def _slot(self, width: float, words: float = 0.0, lines: int = 1,
              tall: float = 0.0) -> tuple[float, float]:
        """Where the next key, `width` points of drawing and `words` points of words beside it,
        starts and its middle: down the column, a row grown for `lines` lines of words and for a
        drawing `tall` points high, or across the band's row, on the next row when it does not
        fit. A group's heading moves down with a first key that does."""
        if self.flow == "down":
            lead = TITLE_LEADING * self.theme.font("body")["size"]
            row = ROW * self.theme.size
            middle = self._row(max(1 + (lines - 1) * lead / row, (tall + row / 4) / row))
            if self.y < -1e-6:
                raise TableFull(f"the keys run {-self.y:.0f} pt past the column's foot: the "
                                "other size's column, or fewer keys")
            return 0.0, middle
        size = self.theme.size
        if self.x > 0 and self.x + width + words > self.width_pt:
            self.line, self.x = self.line + 1, 0.0
            if self._top() - self.band(self.theme) * 72 < -1e-6:
                raise BandFull("the legend's band is full: give the canvas more legend_rows")
            if self.group is not None and self.keys == 0:
                self.group.set_position((self.group.get_position()[0] - self._head_x,
                                         self._top() - ink("H", self.theme.font("label"))[3]))
                self._head_x = 0.0
        x = self.x
        self.x += width + words + KEY_GAP * size
        self.keys += 1
        label_cap = ink("H", self.theme.font("label"))[3]
        return x, self._top() - label_cap - HEAD_GAP * size - ROW * size / 2

    def _text(self, x: float, y: float, text: str, kind: str, align: str = "left",
              anchor: str = "middle", weight: int | None = None) -> object:
        """`text` with its ink's left (or right) edge at `x`, and its capitals' middle (or their
        top, with `anchor="top"`) at `y`, in the legend's points, in `weight` if given. Returns
        the artist."""
        kw = self.theme.font(kind) | ({"weight": weight} if weight else {})
        s = self.theme.text(kind, text)
        x0, _, x1, _ = ink(s, kw)
        cap = ink("H", kw)[3]
        base = y - cap if anchor == "top" else y - cap / 2
        return self.ax.text(x - (x0 if align == "left" else x1), base, s, ha="left",
                            va="baseline", **kw)

    def _width(self, text: str, kind: str = "body") -> float:
        """The ink's width of `text` set as `kind`, in points."""
        x0, _, x1, _ = ink(self.theme.text(kind, text), self.theme.font(kind))
        return x1 - x0

    def _lines(self, label: str, kind: str = "body") -> list[str]:
        """A key's words in the lines they take: one across the band, which wraps keys, and down
        the column as many as its width needs, broken at spaces into even lines (`wrap`)."""
        if self.flow == "across":
            return [label]
        return wrap(label, self.theme.font(kind), self.width_pt - self.key_w - self.theme.size)

    def _words(self, x: float, y: float, label: str, kind: str = "body") -> None:
        """A key's words beside its drawing, which starts at `x`, their lines centred on `y`."""
        lines = self._lines(label, kind)
        lead = TITLE_LEADING * self.theme.font(kind)["size"]
        for i, line in enumerate(lines):
            self._text(x + self.key_w + self.theme.size, y + ((len(lines) - 1) / 2 - i) * lead,
                       line, kind)

    def _key(self, label: str) -> tuple[float, float]:
        """The slot of a key the usual width with `label` beside it."""
        return self._slot(self.key_w, self.theme.size + self._width(label),
                          len(self._lines(label)))

    def heading(self, text: str) -> None:
        """A heading over the keys that follow, in the label's type. Down the column, its capitals'
        top on the top of the rows it heads (the pitch's top line, for the first) and the first
        row's middle a row below its baseline; across the band, it starts a group, its capitals'
        top on the band's row and the group's keys under it."""
        if self.flow == "down":
            self._text(0, self.y, text, "label", anchor="top")
            self.y -= ink("H", self.theme.font("label"))[3] + ROW * self.theme.size / 2
            return
        if self.x > 0:
            self.x += (GROUP_GAP - KEY_GAP) * self.theme.size
        self._head_x = self.x
        self.group, self.keys = self._text(self.x, self._top(), text, "label", anchor="top"), 0

    def swatch(self, color: str, label: str, kind: str = "line", dashed: bool = False,
               edge: str | None = None, width: float | None = None,
               layer: Theme | None = None) -> None:
        """A key for a line, a patch, a dot, a star or a ring around a player in `color`, dashed
        when what it marks is not real, edged in `edge` (a passing option's border, say), cased
        where the stage needs it unless `layer`, the theme its layer is drawn in, is muted; a
        ring's line `width` points wide, a quarter of the body when None."""
        x0, y = self._key(label)
        t = self.theme
        cased = (layer or t).case(color, t.palette.stage)
        prov = "estimated" if dashed else "measured"
        style_ = t.linestyle(prov)
        if kind == "ring":
            from matplotlib.patches import Circle
            line, r = (0.24 * t.size if width is None else width), 0.55 * t.size
            if cased:
                self.ax.add_patch(Circle((x0 + self.key_w / 2, y), r, fill=False, edgecolor=cased,
                                         lw=2 * line, linestyle=t.linestyle(prov, 2.0, under=1.0)))
            self.ax.add_patch(Circle((x0 + self.key_w / 2, y), r, fill=False, edgecolor=color,
                                     lw=line, linestyle=style_))
        elif kind == "line":
            line, case = 0.24 * t.size, 0.4 * t.size
            if cased:
                self.ax.plot([x0, x0 + self.key_w], [y, y], color=cased, lw=case,
                             linestyle=t.linestyle(prov, case, under=line),
                             solid_capstyle="round", dash_capstyle="round")
            self.ax.plot([x0, x0 + self.key_w], [y, y], color=color, lw=line, linestyle=style_,
                         solid_capstyle="round", dash_capstyle="round")
        elif kind == "patch":
            from matplotlib.patches import Rectangle
            self.ax.add_patch(Rectangle((x0, y - 0.35 * t.size), self.key_w, 0.7 * t.size,
                                        facecolor=color, edgecolor=edge or cased or "none",
                                        lw=1.5 if (edge or cased) else 0, linestyle=style_))
        elif kind == "star":
            from matplotlib.patches import Polygon
            self.ax.add_patch(Polygon(star(np.array([x0 + self.key_w / 2, y]),
                                           0.6 * t.size * STAR_AREA), closed=True,
                                      facecolor=color, edgecolor=edge or cased or t.palette.stage,
                                      lw=1.2))
        else:
            self.ax.scatter([x0 + self.key_w / 2], [y], s=(1.2 * t.size) ** 2, color=color,
                            edgecolors=edge or cased or t.palette.stage, linewidths=1.2,
                            linestyle=style_)
        self._words(x0, y, label)

    def square(self, color: str, label: str, side: float) -> None:
        """A tile's key: a square `side` points across, as large as the pitch draws it, in
        `color`, centred in a key's place, its row down the column as tall as it needs."""
        from matplotlib.patches import Rectangle
        x0, y = self._slot(self.key_w, self.theme.size + self._width(label),
                           len(self._lines(label)), side)
        self.ax.add_patch(Rectangle((x0 + (self.key_w - side) / 2, y - side / 2), side, side,
                                    facecolor=color, edgecolor="none"))
        self._words(x0, y, label)

    def ramp(self, cmap: Colormap, low: str, high: str, what: str,
             under: str | None = None) -> None:
        """A colour bar, its two ends named, saying what it measures, as the viewer's legend draws
        a surface. A map with opacity is laid over `under`, the colour the surface sits on, so the
        bar reads as the pitch does. Down the column it is the column's width, `what` above it and
        the ends under it; across the band it is a group of its own headed `what`, or joins an
        empty group's heading after a middle dot, with the ends either side of the bar. With no
        `what`, a key whose count says it already, the bar goes on alone."""
        t = self.theme
        if self.flow == "down":
            if what:
                self._text(0, self._row(), what, "caption")
            y = self._row(0.6)
            self._bar(cmap, (0, self.width_pt, y - 0.3 * t.size, y + 0.3 * t.size), under)
            y_end = self._row(0.8)
            self._text(0, y_end, low, "chip")
            self._text(self.width_pt, y_end, high, "chip", align="right")
            return
        if what and self.group is not None and self.keys == 0:
            self.group.set_text(f"{self.group.get_text()} · {what}")
        elif what:
            self.heading(what)
        bar_w, gap = RAMP_W * t.size, 0.6 * t.size
        low_w, high_w = self._width(low, "chip"), self._width(high, "chip")
        x0, y = self._slot(low_w + gap + bar_w, gap + high_w)
        self._text(x0, y, low, "chip")
        self._bar(cmap, (x0 + low_w + gap, x0 + low_w + gap + bar_w, y - 0.3 * t.size,
                         y + 0.3 * t.size), under)
        self._text(x0 + low_w + 2 * gap + bar_w, y, high, "chip")

    def _bar(self, cmap: Colormap, box: tuple[float, float, float, float],
             under: str | None) -> None:
        from matplotlib.patches import Rectangle
        if under:
            self.ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                        facecolor=under, edgecolor="none", zorder=0.5))
        self.ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto", extent=box,
                       zorder=1)

    def comet(self, color: str, label: str, ahead: bool = False, bold: bool = False) -> None:
        """A path's key as the pitch draws it (`trackviz.viz.paths`): the comet, thin and faint at
        its tail, or with `ahead` the faded comet of what came next, widening to its round end, at
        a bold path's opacities with `bold`. A key keeps its width either way."""
        from . import paths
        x0, y = self._key(label)
        head = 0.5 * self.theme.size
        x = x0 + np.linspace(0, self.key_w - (head / 2 if ahead else 0), 64)
        widths = (head * style.COMET_M[0] / style.COMET_M[1], head)
        fade = style.BOLD_AHEAD_ALPHA if bold else style.AHEAD_ALPHA
        alphas = fade if ahead else style.COMET_ALPHA
        paths.ribbon(self.ax, np.c_[x, np.full_like(x, y)], np.linspace(0, 1, len(x)), widths,
                     alphas, color, paths.pixels_per_unit(self.ax, self.theme.dpi), 3,
                     end=head / 2 if ahead else 0.0)
        self._words(x0, y, label)

    def arrow(self, color: str, label: str, layer: Theme | None = None,
              real: bool = True) -> None:
        """A velocity's key: the pitch's arrow, its head no taller than a row, cased as `swatch`
        cases its key, or a dashed outline when the velocity is not `real`."""
        from . import paths
        x0, y = self._key(label)
        shaft = 0.3 * self.theme.size
        sizes = tuple(shaft * m / paths.ARROW_M[0] for m in paths.ARROW_M)
        paths.arrow(self.ax, np.array([x0, y]), np.array([1.0, 0.0]), self.key_w, sizes, color,
                    (layer or self.theme).case(color, self.theme.palette.stage), real, 3)
        self._words(x0, y, label)

    def note(self, words: str, value: str = "") -> None:
        """A line of words with no key, for what a key cannot say: what a moved frame lacks, or
        a quantity with its `value`. Down the column the words start on its left edge, on as many
        even lines as its width needs, and the value ends on its right one; across the band the
        two run on as one."""
        t = self.theme
        if self.flow == "across":
            text = f"{words} {value}".strip()
            x0, y = self._slot(self._width(text))
            self._text(x0, y, text, "body")
            return
        room = self.width_pt - (self._width(value) + t.size if value else 0.0)
        lines = wrap(words, t.font("body"), room)
        _, y = self._slot(0.0, lines=len(lines))
        lead = TITLE_LEADING * t.font("body")["size"]
        for i, line in enumerate(lines):
            self._text(0.0, y + ((len(lines) - 1) / 2 - i) * lead, line, "body")
        if value:
            self._text(self.width_pt, y, value, "body", align="right")

    def lane(self, color: str, label: str, height: float, start: float, alpha: float,
             edges: list[str] | tuple = (), edge_pt: float = 1.0, case: str | None = None,
             case_pt: float = 0.0) -> None:
        """A lane's key as the pitch draws one (`trackviz.viz.per_pair`): `start` of its width at
        the left, `height` points wide at the right, filled at `alpha`, its sides and right end
        edged `edge_pt` wide in `edges`, one colour, or one each side meeting at the end, and
        cased `case_pt` wide in `case` round the outside, as the pitch cases it."""
        from matplotlib.patches import PathPatch, Polygon
        x0, y = self._key(label)
        h1 = height / 2
        h0 = start * h1
        xy = np.array([(x0, y + h0), (x0 + self.key_w, y + h1), (x0 + self.key_w, y - h1),
                       (x0, y - h0)])
        lane = self.ax.add_patch(Polygon(xy, closed=True, facecolor=color, alpha=alpha,
                                         edgecolor="none"))
        ring = band(xy, case_pt) if case else None
        if ring is not None:
            self.ax.add_patch(PathPatch(ring, facecolor=case, alpha=alpha, edgecolor="none"))
        middle = (xy[1] + xy[2]) / 2
        runs = ([(xy, edges[0])] if len(edges) == 1 else
                [(np.array([xy[0], xy[1], middle]), edges[0]),
                 (np.array([xy[3], xy[2], middle]), edges[1])] if len(edges) == 2 else [])
        for p, c in runs:
            self.ax.plot(*p.T, color=c, lw=edge_pt, solid_joinstyle="miter",
                         solid_capstyle="butt", clip_path=lane)
        self._words(x0, y, label)

    def _token(self, x: float, y: float, shirt: str, number: str, text: str,
               diameter: float) -> None:
        """A player as the pitch draws him (`trackviz.viz.players`), centred on (x, y): a token
        `diameter` points across in his `shirt`'s colour, outlined as on the stage, and `text`,
        his number, on it in the `number` colour."""
        from matplotlib.patches import Circle, PathPatch
        from matplotlib.transforms import Affine2D

        from .players import NUMBER_SHARE
        t = self.theme
        self.ax.add_patch(Circle((x, y), diameter / 2, facecolor=shirt, lw=1.0,
                                 edgecolor=style.casing(shirt, t.palette.stage) or t.palette.stage))
        face = t.font("label")
        self.ax.add_patch(PathPatch(centred(text, (tuple(face["family"]), face["weight"])),
                                    facecolor=number, edgecolor="none",
                                    transform=Affine2D().scale(NUMBER_SHARE * diameter)
                                    .translate(x, y) + self.ax.transData))

    def table(self, header: Sequence[str],
              rows: Sequence[tuple[str, str, str, Sequence[str], Sequence[bool]]],
              diameter: float) -> None:
        """A table down the column: `header` over its columns in the caption's type, then a row
        each of `rows`, (shirt, number colour, number, cells, bold), the player's token in a key's
        place and his cells where a key's words start, each column TABLE_GAP bodies from the last,
        as wide as its header or its widest cell, the header centred on it and the cells set right
        on one edge in the body's type with tabular figures (`_cell`), a bold one in TABLE_BOLD,
        so the column reads centred under its header and its figures line up. A token is
        `diameter` points across, the pitch's own, and TABLE_TOKEN of its row at the most, so
        the rows of a window's table do not run into each other. Down the column only; one too
        wide or too long for what is left of it fails, naming the sizes, rather than run past
        the panel, unless `cut` is set: then a table too long lists its first rows, as many as
        fit `cut` rows short, the order they come in deciding, and under them how many it leaves
        out (TABLE_MORE)."""
        if self.flow != "down":
            raise ValueError("a table runs down a column: give the canvas legend='side'")
        t = self.theme
        diameter = min(diameter, TABLE_TOKEN * ROW * t.size)
        start, gap = self.key_w + t.size, TABLE_GAP * t.size
        bold = t.font("body") | {"weight": TABLE_BOLD}

        def span(cell: str) -> float:
            e = tabular(cell, bold)[0].get_extents() if cell else None
            return e.x1 - e.x0 if e is not None else 0.0

        heads = [self._width(h, "caption") for h in header]
        spans = [max([span(r[3][i]) for r in rows], default=0.0) for i in range(len(header))]
        widths = np.maximum(heads, spans)
        rights = start + np.cumsum(widths) + gap * np.arange(len(widths))
        middles = rights - widths / 2
        if len(rights) and rights[-1] > self.width_pt + 1e-6:
            raise TableFull(f"the table is {rights[-1]:.0f} pt wide and its column "
                            f"{self.width_pt:.0f} pt: list fewer columns")
        tall = (TABLE_HEAD + len(rows)) * ROW * t.size
        every = len(rows)
        if tall > self.y + 1e-6 and self.cut is None:
            raise TableFull(f"the table is {tall:.0f} pt tall and its column has "
                            f"{self.y:.0f} pt left: list fewer rows")
        if tall > self.y + 1e-6 or self.cut:
            # the rows that fit with a line under them for those left out, `cut` fewer, also where
            # the table fits whole and what runs past the column is the keys under it
            fit = int(np.floor(self.y / (ROW * t.size) - TABLE_HEAD - 1 + 1e-6))
            rows = rows[:max(min(fit, every) - self.cut, 0)]
        self.listed = len(rows)
        y = self._row(TABLE_HEAD)
        for h, middle, w in zip(header, middles, heads):
            self._text(middle - w / 2, y, h, "caption")
        edges = middles + np.array(spans) / 2
        for shirt, number, text, cells, strong in rows:
            y = self._row()
            self._token(self.key_w / 2, y, shirt, number, text, diameter)
            for cell, edge, b in zip(cells, edges, strong):
                if cell:
                    self._cell(edge, y, cell, bool(b))
        if len(rows) < every:
            self.note(TABLE_MORE.format(n=every - len(rows)))

    def _cell(self, x: float, y: float, text: str, bold: bool) -> None:
        """A table's cell with its ink's right edge at `x` and its capitals' middle at `y`, in the
        legend's points, set in the body's type, TABLE_BOLD when `bold`, its figures tabular, as
        one vector path (`tabular`), and recorded in `cells`."""
        from matplotlib.patches import PathPatch
        from matplotlib.transforms import Affine2D
        kw = self.theme.font("body") | ({"weight": TABLE_BOLD} if bold else {})
        path = tabular(text, kw)[0]
        base = y - ink("H", kw)[3] / 2
        self.ax.add_patch(PathPatch(path, facecolor=kw["color"], edgecolor="none",
                                    transform=Affine2D().translate(x - path.get_extents().x1,
                                                                   base) + self.ax.transData))
        self.cells.append(Cell(text, x, base, bold))

    def ball(self, label: str = "Ball") -> None:
        """The ball's key: the Telstar the pitch draws."""
        x0, y = self._key(label)
        telstar(self.ax, x0 + self.key_w / 2, y, 0.55 * self.theme.size)
        self._words(x0, y, label)

    def direction(self, towards: str = "right", label: str = "Attacking direction") -> None:
        """Four chevrons pointing the way the team in focus attacks as the pitch is drawn, one of
        DIRECTIONS, fading in along the row towards it, or from its left for up and down."""
        from matplotlib.patches import Polygon
        if towards not in DIRECTIONS:
            raise ValueError(f"a direction points {', '.join(DIRECTIONS)}, not {towards!r}")
        x0, y = self._key(label)
        t = self.theme
        w, h = self.key_w / 6, 0.9 * t.size
        right = towards != "left"
        for i in range(4):
            x = x0 + (i * self.key_w / 4 if right else self.key_w - i * self.key_w / 4)
            if towards in ("right", "left"):
                tip, back = (x + w, x) if right else (x - w, x)
                corners = [(back, y + h / 2), (tip, y), (back, y - h / 2)]
            else:
                s = 1 if towards == "up" else -1
                corners = [(x, y - s * w / 2), (x + h / 2, y + s * w / 2),
                           (x + h, y - s * w / 2)]
            self.ax.add_patch(Polygon(corners, facecolor=t.palette.ink, edgecolor="none",
                                      alpha=0.32 + 0.18 * i))
        self._words(x0, y, label)

    def disc(self, color: str, number: str, label: str) -> None:
        """A key holding a number, a map's count or a shirt's: a disc DISC bodies across in
        `color` in a key's place, a pill where the number needs more room, edged in the ink that
        reads where `color` does not hold 3:1 on the stage, and the number centred by its ink in
        the label's face, as high on it as a shirt number on its token, in black or white,
        whichever reads on it (TAG_INKS); its words beside it."""
        from matplotlib.patches import FancyBboxPatch, PathPatch
        from matplotlib.transforms import Affine2D

        from .players import NUMBER_SHARE
        t = self.theme
        x0, y = self._key(label)
        d = DISC * t.size
        face = t.font("label")
        path = centred(number, (tuple(face["family"]), face["weight"]))
        ink = path.get_extents()
        em = min(NUMBER_SHARE * d, (self.key_w - 2 * DISC_PAD * d) / (ink.x1 - ink.x0))
        w = min(max(d, (ink.x1 - ink.x0) * em + 2 * DISC_PAD * d), self.key_w)
        cx = x0 + self.key_w / 2
        self.ax.add_patch(FancyBboxPatch((cx - w / 2, y - d / 2), w, d, facecolor=color,
                                         boxstyle=f"round,pad=0,rounding_size={d / 2}",
                                         edgecolor=t.case(color, t.palette.stage) or "none",
                                         lw=1.2))
        self.ax.add_patch(PathPatch(path, edgecolor="none",
                                    facecolor=max(TAG_INKS, key=lambda i: style.contrast(color, i)),
                                    transform=Affine2D().scale(em).translate(cx, y)
                                    + self.ax.transData))
        self._words(x0, y, label)

    def gap(self, rows: float = 0.5) -> None:
        """Space before the next group of keys: `rows` rows down the column, as wide across."""
        if self.flow == "down":
            self._row(rows)
        else:
            self.x += ROW * self.theme.size * rows


def star(centre: np.ndarray, r: float) -> np.ndarray:
    """(10, 2) a regular five-pointed star's outline about `centre`, `r` out to its points, one
    pointing up."""
    a = np.pi / 2 + np.arange(10) * np.pi / 5
    reach = np.where(np.arange(10) % 2, r * STAR_INNER, r)
    return centre + np.c_[reach * np.cos(a), reach * np.sin(a)]


def band(xy: np.ndarray, width: float) -> Path | None:
    """The band `width` wide round the convex polygon `xy` (n, 2), outside it: each side moved out
    by `width`, the sides meeting at mitred corners, and the polygon itself the hole, so a casing
    leaves a translucent mark's own colour as it is; None for a polygon with no area."""
    from matplotlib.path import Path
    p = np.asarray(xy, float)
    q = np.roll(p, -1, axis=0)
    d = q - p
    length = np.hypot(*d.T)
    turn = np.sign((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())    # 1 anticlockwise, -1 not
    if not turn or not length.all():
        return None
    n = turn * np.c_[d[:, 1], -d[:, 0]] / length[:, None]             # each side's outward normal
    m = np.roll(n, 1, axis=0) + n
    outer = p + width * m / (m * n).sum(1)[:, None]
    codes = [Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY]
    return Path(np.vstack([outer, outer[:1], p[::-1], p[-1:]]), codes * 2)


def telstar(ax: Axes, x: float, y: float, r: float, zorder: float = 10) -> list:
    """A Telstar ball of radius `r` in `ax`'s data units at (x, y): a white disc, a centre pentagon
    and five outer pentagons clipped to the disc, outlined in the stage's darkest ink. Returns its
    artists, so a video frame can move them. For data units that are not square, pass an axes
    whose aspect is equal."""
    from matplotlib.patches import Circle, Polygon
    dark = style.INKS[1]
    disc = Circle((x, y), r, facecolor=style.INKS[0], edgecolor=dark, lw=1.0, zorder=zorder)
    ax.add_patch(disc)
    arts = [disc]

    def pentagon(cx: float, cy: float, size: float, turn: float) -> Polygon:
        a = np.linspace(0, 2 * np.pi, 6)[:-1] + turn
        return Polygon(np.c_[cx + size * np.sin(a), cy + size * np.cos(a)], closed=True,
                       facecolor=dark, edgecolor="none", zorder=zorder + 0.1)

    arts.append(ax.add_patch(pentagon(x, y, 0.38 * r, 0.0)))
    for k in range(5):
        a = 2 * np.pi * k / 5
        p = ax.add_patch(pentagon(x + 0.95 * r * np.sin(a), y + 0.95 * r * np.cos(a), 0.30 * r, a))
        p.set_clip_path(disc)
        arts.append(p)
    return arts
