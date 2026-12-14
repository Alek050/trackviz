"""The look of a figure: which palette and type it is drawn in, whose logo it carries, how its text,
axes and marks are set, and how what is not real is told apart.

A `Theme` wraps a `trackviz.style.Palette` and adds what only a figure needs: the logo, the credit
line, the body size the type scale hangs from, the pitch lines' opacity, font files of one's own,
and matplotlib's settings for axes, text and saved files, with one's own over them (`rc`). It is
passed to a renderer per call, set for a block of code, or read from TOML files (`Theme.load`),
and `context` sizes its type for a medium:

    with Theme.preset("skillcorner", "light").context("talk"):
        ...                      # every figure drawn here takes it, unless one is passed

Entering it registers the shipped fonts and its own and applies its settings through
`matplotlib.rc_context`, so they are undone on exit; nothing is set at import, and a user's own
style sheet stays in force outside the block.
"""
from __future__ import annotations

import contextvars
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from .. import style
from ..layers import Provenance

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

# The credit the provider asks of work built on its open data, as its own articles close.
CREDIT = "Created using SkillCorner Open Data"
# The body size the type scale hangs from: at 11 pt a label's and a caption's x-height reach 0.2
# degrees seen from 50 cm at the figure's own size, the critical print size of Legge & Bigelow
# (2011); at 10 they were 0.186 (docs/research/checks/design_audit.py, M12). A medium's type is
# that body on the scale of seaborn's plotting contexts, "notebook" the base, so the other three
# reach the same angle from 40, 75 and 100 cm.
BODY_PT = 11.0
CONTEXTS = {"paper": 0.8, "notebook": 1.0, "talk": 1.5, "poster": 2.0}
# Dashed means not real, and nothing else; the dash, 4 line widths on and 3 off, set by eye.
LINESTYLES = {"measured": "solid", "provider model": "solid", "derived": "solid",
              "estimated": (0, (4, 3)), "moved": (0, (4, 3))}
_CURRENT: contextvars.ContextVar[Theme | None] = contextvars.ContextVar("theme", default=None)


def _logo(mode: style.Mode) -> Path:
    return Path(str(files("trackviz") / "brand" / f"trackviz-logo-horizontal-on-{mode}.png"))


@dataclass(frozen=True)
class Theme:
    """A palette with its logo, credit and type size, and matplotlib's settings for it.

    palette      the colours and the font families (`trackviz.style.palette`)
    logo         an image file for the header; None takes trackviz's logo for the palette's mode,
                 and False draws none
    credit       the footer's credit line, the one the provider asks of its open data; "" draws none
    size         the body text in points, BODY_PT unless a medium's `context` sets it; every other
                 kind of text scales from it (`style.TYPE`)
    dpi          the resolution figures are saved at
    chip         the chips' shape: "pill", as the viewer draws them, or "chamfer", the cut corner of
                 SkillCorner's own chips and panels
    lines_alpha  the pitch's lines' opacity, their colour the palette's `lines`
    fonts        font files of one's own, one or several, registered so the palette's `display` and
                 `text` can name their families
    rc           matplotlib's settings over the theme's own, as `matplotlib.rc_context` takes them;
                 the text is placed by its measured ink, so `text.hinting` is best left as it is
    """

    palette: style.Palette = field(default_factory=style.palette)
    logo: Path | str | bool | None = None
    credit: str = CREDIT
    size: float = BODY_PT
    dpi: int = 200
    chip: Literal["pill", "chamfer"] = "pill"
    lines_alpha: float = 1.0
    fonts: tuple[str, ...] = ()
    rc: Mapping[str, object] = field(default_factory=dict, hash=False)
    _stack: list = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        one = isinstance(self.fonts, (str, Path))
        object.__setattr__(self, "fonts", tuple(map(str, [self.fonts] if one else self.fonts)))

    @classmethod
    def preset(cls, name: str = "trackviz", mode: style.Mode = "dark", *,
               display: str | Sequence[str] | None = None, text: str | Sequence[str] | None = None,
               title_italic: bool | None = None, **colours: str) -> Theme:
        """The preset's palette in a mode, any colour or font family replaced
        (`trackviz.style.palette`), with its chips' shape."""
        return cls(palette=style.palette(name, mode, display=display, text=text,
                                         title_italic=title_italic, **colours),
                   chip="chamfer" if name == "skillcorner" else "pill")

    @classmethod
    def load(cls, *paths: str | Path) -> Theme:
        """A theme from TOML files, each over the ones before, a club's and then a figure's say:
        `name` and `mode` pick the preset, `display`, `text`, `title_italic` and a [colours] table
        take `trackviz.style.palette`'s keywords, `context` a medium, an [rc] table matplotlib's
        settings, and any other key a field of the theme (`size`, `credit`, `logo`, `fonts`, ...),
        a `size` over a `context`'s. A `logo` or `fonts` path is read against the folder of the
        file that names it; a key the theme does not take is an error that lists those it does."""
        import tomllib
        cfg: dict = {}
        for path in map(Path, paths):
            with path.open("rb") as f:
                new = tomllib.load(f)
            new |= {k: _against(path.parent, new[k]) for k in ("logo", "fonts") if k in new}
            cfg |= {k: cfg[k] | v if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
                    for k, v in new.items()}
        palette = {k: cfg.pop(k) for k in ("name", "mode", "display", "text", "title_italic")
                   if k in cfg}
        theme = cls.preset(**palette, **cfg.pop("colours", {}))
        if "context" in cfg:
            theme = theme.context(cfg.pop("context"))
        own = sorted(f.name for f in fields(cls) if f.init and f.name != "palette")
        if unknown := sorted(set(cfg) - set(own)):
            raise KeyError(f"no theme setting called {', '.join(unknown)}: name, mode, display, "
                           f"text, title_italic, [colours], context, {', '.join(own)}")
        return theme.but(**cfg)

    def but(self, **changes: object) -> Theme:
        """A copy with some fields changed: theme.but(size=12, credit="...")."""
        return replace(self, **changes)

    def context(self, medium: str) -> Theme:
        """A copy with its type sized for a medium (CONTEXTS): "notebook" the body the figures are
        measured at, and "paper", "talk" or "poster" scaled from it."""
        if medium not in CONTEXTS:
            raise KeyError(f"no context {medium!r}: {', '.join(CONTEXTS)}")
        return self.but(size=BODY_PT * CONTEXTS[medium])

    def muted(self) -> Theme:
        """The theme a secondary layer is drawn in when layers combine, the rest of it unchanged:
        every colour halfway to the stage and no casings (`trackviz.style.muted`), kits included
        (`trackviz.style.Palette.tone`). A colour-blind reader can confuse a muted colour with
        another at full strength, so the two layers differ in kind of mark, a field under lanes,
        rings or lines, and never two fields."""
        return replace(self, palette=style.muted(self.palette))

    # ── colour ────────────────────────────────────────────────────────────────────────────────

    def colour(self, role: str) -> str:
        """A layer's colour by its style token, a role or a meaning; "ink" is the palette's ink,
        the carrier's ring's."""
        return self.palette.ink if role == "ink" else self.palette[role]

    def casing(self, role: str, surface: str = "stage") -> str | None:
        """The ink a layer's mark is outlined in on a surface of the palette (`case`)."""
        return self.case(self.palette[role], self.palette.surfaces[surface])

    def case(self, color: str, under: str) -> str | None:
        """The ink a layer's mark of `color` is outlined in on the colour `under`, None when it
        reads alone (`trackviz.style.casing`) and on a muted theme, whose layer recedes uncased."""
        return None if self.palette.fade else style.casing(color, under)

    def sequential(self, role: str) -> Colormap:
        """A one-team or one-layer quantity, from the stage to the layer's colour."""
        return style.colormap(style.sequential(self.palette[role], self.palette), role)

    def diverging(self, left: str, right: str) -> Colormap:
        """A two-team quantity from `left` through the stage to `right`, two hex colours such as
        the teams' shirts (`trackviz.style.diverging`)."""
        return style.colormap(style.diverging(left, right, self.palette), "diverging")

    @staticmethod
    def linestyle(provenance: Provenance, width: float = 1.0,
                  under: float | None = None) -> str | tuple:
        """Solid for what was measured or computed, dashed for the estimated and the moved.

        matplotlib scales a dash pattern by the line's width; a casing `width` points wide drawn
        `under` a line `under` points wide gets the line's dashes in absolute length, so with
        round caps on both each dash of the line sits inside a dash of its casing."""
        style_ = LINESTYLES[provenance]
        if style_ == "solid" or under is None:
            return style_
        offset, (on, off) = style_
        k = under / width
        return offset, (on * k, off * k)

    # ── type ──────────────────────────────────────────────────────────────────────────────────

    def font(self, kind: str) -> dict:
        """matplotlib text keywords for a kind of text of `style.TYPE`: family, weight, size, slant
        and colour (captions in the muted ink, the rest in the ink). The families are the
        palette's that matplotlib knows, the shipped ones and the theme's `fonts` registered
        first, so a face that is not installed (Shentox, say) is passed over without a warning."""
        spec, p = style.TYPE[kind], self.palette
        stack = p.display if spec.family == "display" else p.text
        return {"family": [f for f in stack if f in _families(self.fonts)] or list(stack),
                "weight": spec.weight, "size": self.size * spec.scale,
                "style": "italic" if kind == "title" and p.title_italic else "normal",
                "color": p.mute if kind == "caption" else p.ink}

    def text(self, kind: str, s: str) -> str:
        """`s` as that kind of text is set: in capitals for a chip."""
        return s.upper() if style.TYPE[kind].caps else s

    # ── the logo ──────────────────────────────────────────────────────────────────────────────

    def logo_image(self) -> np.ndarray | None:
        """The logo as an RGBA array cropped to what it draws, its glow included, which a header
        sizes by its ink (`ink_rows`); None when the theme draws none."""
        if self.logo is False:
            return None
        path = _logo(self.palette.mode) if self.logo in (None, True) else Path(self.logo)
        return cropped(str(path))

    # ── matplotlib ────────────────────────────────────────────────────────────────────────────

    def rcparams(self) -> dict:
        """The matplotlib settings a figure in this theme is drawn and saved with, `rc`'s last."""
        p = self.palette
        from cycler import cycler
        return {
            "font.family": "sans-serif", "font.sans-serif": list(p.text), "font.size": self.size,
            "text.color": p.ink, "axes.labelcolor": p.mute, "axes.edgecolor": p.rule,
            "axes.facecolor": p.stage, "figure.facecolor": p.stage, "savefig.facecolor": p.stage,
            "xtick.color": p.mute, "ytick.color": p.mute, "grid.color": p.rule,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
            "axes.titleweight": style.TYPE["title"].weight, "legend.frameon": False,
            "axes.prop_cycle": cycler(color=[p[m] for m in ("focus", "safe", "danger")]),
            "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
            # glyphs unhinted, their advances unrounded, so text placed by its ink (`furniture.ink`,
            # a TextPath's) lands where it was measured at any size and dpi; hinted, it lands off
            # by pixels that change with the size, and `tests/test_canvas.py` reads it off them
            "text.hinting": "none",
            # one figure, one size on disk; fonts embedded as TrueType so a paper's PDF stays text
            "savefig.dpi": self.dpi, "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
            "svg.fonttype": "path",
        } | dict(self.rc)

    def __enter__(self) -> Theme:
        import matplotlib
        style.register_fonts(*self.fonts)
        stack = ExitStack()
        stack.enter_context(matplotlib.rc_context(self.rcparams()))
        token = _CURRENT.set(self)
        stack.callback(_CURRENT.reset, token)
        self._stack.append(stack)
        return self

    def __exit__(self, *exc: object) -> None:
        self._stack.pop().close()


def current(theme: Theme | None = None) -> Theme:
    """The theme a renderer draws in: the one passed, else the one of the enclosing `with`, else
    trackviz's dark one."""
    return theme or _CURRENT.get() or Theme()


@lru_cache(maxsize=8)
def _families(fonts: tuple[str, ...] = ()) -> frozenset[str]:
    """The font families matplotlib can find, after registering the shipped ones and `fonts`."""
    from matplotlib import font_manager
    style.register_fonts(*fonts)
    return frozenset(f.name for f in font_manager.fontManager.ttflist)


def _against(folder: Path, value: object) -> object:
    """A path, or a list of them, from a theme file, read against the file's folder; anything
    else, a logo's True or False, as it is."""
    if isinstance(value, str):
        return str(folder / Path(value).expanduser())
    if isinstance(value, list):
        return [str(folder / Path(v).expanduser()) for v in value]
    return value


@lru_cache(maxsize=8)
def cropped(path: str) -> np.ndarray:
    """An image file as RGBA, cropped to what it draws, a faint glow included: the logo, or a
    crest."""
    import PIL.Image
    img = np.asarray(PIL.Image.open(path).convert("RGBA"))
    ys, xs = np.nonzero(img[..., 3] > 2)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def ink_span(img: np.ndarray, across: bool = False) -> tuple[int, int]:
    """The first and the last row of an RGBA image that hold its ink, alpha over half, its faint
    glow left out; with `across`, the first and the last column."""
    lines = np.flatnonzero((img[..., 3] > 127).any(0 if across else 1))
    return int(lines[0]), int(lines[-1])


def ink_rows(img: np.ndarray) -> int:
    """How many rows of an RGBA image hold its ink (`ink_span`): what a logo is sized by, so the
    dark mode's, which glows, comes out as large as the light's."""
    first, last = ink_span(img)
    return last - first + 1
