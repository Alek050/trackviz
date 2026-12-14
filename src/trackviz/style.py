"""The colour and type standard: one set of tokens that the 2D figure, the video and the 3D viewer
all draw with, so a layer looks the same wherever it is drawn.

A `Palette` names each colour by what it is for. Its surfaces are the stage, the panels and the
text; its meanings are the layers' colours: a layer's output names a role as its `style` token
(`trackviz.layers.Output`), and each role draws in the colour of what it means (MEANINGS). A few
meanings serve every layer, green what a team can reach, red what is dangerous or bad, one colour
for what a model points at without taking a side, and the mode's ink for the rest, so every figure
speaks with the same few colours and two layers that mean different things never share one.
Presets ship in a dark and a light mode, and any colour is a parameter (`palette`), so a club's
colours or a provider's go in without touching the code. `check` measures whether a palette still
reads: every two meanings apart for readers with and without a colour-vision deficiency, since any
layers can be on together, and every meaning against the stage, the panels and the turf, in either
mode. When layers combine, one is drawn at full strength and the others in `muted`'s palette,
halfway to the stage, which is also what tells apart two layers of one meaning.

Colour maps follow the quantity. A surface keeps the colour of what it means and its value sets its
opacity, in steps that look even over what it sits on (`even`); a two-team surface takes each team's
shirt on its side of the middle, both moved to one lightness (`team_ends`), so neither team looks
stronger by its kit. Kits too close to tell apart, or too grey to carry a hue, fall back to
Crameri's maps, which `crameri` loads from cmcrameri (Scientific colour maps 8.0, MIT). `sequential`
and `diverging` build opaque ramps, from the stage to one colour or from one team through the stage
to the other, as colour maps for a figure of one's own (`Theme.sequential`, `Theme.diverging`).

A path, a trail or what a player did next, is the same comet in every renderer, its widths and
opacities here (COMET_M and the rest), as the viewer draws its runs; a few paths that are a
figure's point, a player's runs, are drawn bold (BOLD).

Fonts ship with the package under the SIL Open Font License, Chakra Petch for display and Inter for
text, and register with matplotlib, with any font files of one's own, only when `register_fonts` is
called: nothing here touches matplotlib at import.

The colour science: WCAG 2.x contrast; CIELAB and CIEDE2000 (Sharma, Wu & Dalal 2005), which the
goalkeepers' colours are chosen by (`trackviz.kitcolours.keepers`) and a surface's steps are made
even by (`even`, the measure of Crameri et al. 2020); OKLab (Ottosson 2020), in which the
distances and the ramps are taken; and Machado, Oliveira & Fernandes (2009) at severity 1, which
simulates protanopia and deuteranopia. Their model is not meant for tritanopia ("our model is not
intended to handle tritanopia"), so the tritan reading is an approximation `check` reports and
never fails on.
"""
from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

Mode = Literal["dark", "light"]
CVD = ("protan", "deutan", "tritan")

# ── colour science ──────────────────────────────────────────────────────────────────────────────

# sRGB's primaries in XYZ and the D65 white point, the values CIELAB is taken against
SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
D65 = np.array([0.95047, 1.0, 1.08883])
# Ottosson's OKLab, from linear sRGB: M1 to LMS, the cube root, M2 to Lab
OK_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                  [0.2119034982, 0.6806995451, 0.1073969566],
                  [0.0883024619, 0.2817188376, 0.6299787005]])
OK_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                  [1.9779984951, -2.4285922050, 0.4505937099],
                  [0.0259040371, 0.7827717662, -0.8086757660]])
# Machado, Oliveira & Fernandes (2009) at severity 1.0, on linear sRGB, as pre-computed in
# Machado's thesis (2010) and shipped by colour-science (tests/test_style.py)
MACHADO_2009 = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}


def srgb(colors: Sequence[str]) -> np.ndarray:
    """(n, 3) sRGB in [0, 1] of hex colours, '#rrggbb' in either case."""
    out = []
    for c in colors:
        h = c.strip().lstrip("#")
        if len(h) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in h):
            raise ValueError(f"{c!r} is not a #rrggbb colour")
        out.append([int(h[i:i + 2], 16) for i in (0, 2, 4)])
    return np.array(out, float).reshape(-1, 3) / 255


def linear(colors: Sequence[str]) -> np.ndarray:
    """(n, 3) linear-light sRGB of hex colours."""
    return decode(srgb(colors))


def decode(rgb: np.ndarray) -> np.ndarray:
    """(n, 3) linear-light sRGB of sRGB in [0, 1], `encode`'s inverse."""
    s = np.atleast_2d(rgb)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def encode(rgb_linear: np.ndarray) -> np.ndarray:
    """(n, 3) sRGB in [0, 1] of linear-light sRGB, clipped to the gamut."""
    c = np.clip(np.atleast_2d(rgb_linear), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def to_hex(rgb_linear: np.ndarray) -> list[str]:
    """Hex colours of (n, 3) linear-light sRGB, clipped to the gamut."""
    return ["#" + "".join(f"{round(v * 255):02x}" for v in row) for row in encode(rgb_linear)]


def contrast(a: str, b: str) -> float:
    """WCAG 2.x's contrast ratio of two colours, from 1 to 21."""
    dark, light = sorted(linear([a, b]) @ [0.2126, 0.7152, 0.0722])
    return float((light + 0.05) / (dark + 0.05))


def lab(colors: Sequence[str]) -> np.ndarray:
    """(n, 3) CIELAB, D65, of hex colours."""
    return lab_rgb(srgb(colors))


def lab_rgb(rgb: np.ndarray) -> np.ndarray:
    """(n, 3) CIELAB, D65, of (n, 3) sRGB in [0, 1], unrounded."""
    xyz = decode(rgb) @ SRGB_TO_XYZ.T / D65
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def ciede2000(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """CIEDE2000 difference between CIELAB colours `p` and `q`, arrays (..., 3) that broadcast, as
    Sharma, Wu & Dalal (2005) write it with kL = kC = kH = 1. A colour with no chroma has no hue
    to compare, which the formula treats apart (`grey`)."""
    l1, a1, b1 = np.moveaxis(p, -1, 0)
    l2, a2, b2 = np.moveaxis(q, -1, 0)
    mean_c = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 1 + 0.5 * (1 - np.sqrt(mean_c ** 7 / (mean_c ** 7 + 25 ** 7)))
    a1, a2 = g * a1, g * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    grey = c1 * c2 == 0
    dh = np.where(grey, 0, h2 - h1)
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    s = h1 + h2
    wrap = np.where(s < 360, s + 360, s - 360)
    mean_h = np.where(grey, s, np.where(np.abs(h1 - h2) <= 180, s, wrap) / 2)
    t = (1 - 0.17 * np.cos(np.radians(mean_h - 30)) + 0.24 * np.cos(np.radians(2 * mean_h))
         + 0.32 * np.cos(np.radians(3 * mean_h + 6)) - 0.20 * np.cos(np.radians(4 * mean_h - 63)))
    mean_l, mean_c = (l1 + l2) / 2, (c1 + c2) / 2
    chroma_pow = np.sqrt(mean_c ** 7 / (mean_c ** 7 + 25 ** 7))
    rotation = -np.sin(np.radians(60 * np.exp(-(((mean_h - 275) / 25) ** 2)))) * 2 * chroma_pow
    d_l = (l2 - l1) / (1 + 0.015 * (mean_l - 50) ** 2 / np.sqrt(20 + (mean_l - 50) ** 2))
    d_c = (c2 - c1) / (1 + 0.045 * mean_c)
    d_h = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh) / 2) / (1 + 0.015 * mean_c * t)
    return np.sqrt(np.maximum(d_l ** 2 + d_c ** 2 + d_h ** 2 + rotation * d_c * d_h, 0))


def lch_hex(lightness: float, chroma: float, hue: float) -> str | None:
    """The sRGB hex of a CIELCh colour, None where it falls outside the gamut."""
    fy = (lightness + 16) / 116
    f = np.array([fy + chroma * np.cos(np.radians(hue)) / 500, fy,
                  fy - chroma * np.sin(np.radians(hue)) / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * D65
    rgb = np.linalg.solve(SRGB_TO_XYZ, xyz)
    if rgb.min() < 0 or rgb.max() > 1:
        return None
    return to_hex(rgb)[0]


def oklab_linear(rgb_linear: np.ndarray) -> np.ndarray:
    """(n, 3) OKLab of (n, 3) linear-light sRGB."""
    return np.cbrt(np.atleast_2d(rgb_linear) @ OK_M1.T) @ OK_M2.T


def oklab(colors: Sequence[str]) -> np.ndarray:
    """(n, 3) OKLab, L in [0, 1], of hex colours."""
    return oklab_linear(linear(colors))


def oklab_to_linear(ok: np.ndarray) -> np.ndarray:
    """(n, 3) linear-light sRGB of OKLab, unclipped."""
    return (np.atleast_2d(ok) @ np.linalg.inv(OK_M2).T) ** 3 @ np.linalg.inv(OK_M1).T


def oklch(colors: Sequence[str]) -> np.ndarray:
    """(n, 3) OKLCh: lightness, chroma and hue in degrees."""
    L, a, b = oklab(colors).T
    return np.stack([L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360], 1)


def from_oklch(lightness: float, chroma: float, hue: float) -> str:
    """The hex of an OKLCh colour, its chroma reduced by bisection until it fits sRGB, so the
    lightness and the hue are kept."""
    def rgb(c: float) -> np.ndarray:
        h = np.radians(hue)
        return oklab_to_linear(np.array([lightness, c * np.cos(h), c * np.sin(h)]))[0]

    lo, hi = 0.0, chroma
    if rgb(hi).min() < -1e-9 or rgb(hi).max() > 1 + 1e-9:
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if rgb(mid).min() >= -1e-9 and rgb(mid).max() <= 1 + 1e-9 else (
                lo, mid)
        hi = lo
    return to_hex(rgb(hi))[0]


def simulate(colors: Sequence[str], kind: str) -> np.ndarray:
    """(n, 3) linear sRGB of hex colours as a reader with `kind` (protan, deutan or tritan) sees
    them, by Machado et al. (2009) at severity 1, clipped to the gamut."""
    return np.clip(linear(colors) @ MACHADO_2009[kind].T, 0, 1)


def delta_e(a: Sequence[str], b: Sequence[str], kind: str | None = None) -> np.ndarray:
    """(len(a), len(b)) Euclidean distance in OKLab × 100, for normal vision or, with `kind`, as a
    reader with that deficiency sees both colours."""
    return delta_e_rgb(srgb(a), srgb(b), kind)


def delta_e_rgb(a: np.ndarray, b: np.ndarray, kind: str | None = None) -> np.ndarray:
    """`delta_e` of (n, 3) and (m, 3) sRGB in [0, 1], unrounded, as a renderer composes them."""
    pa, pb = (oklab_linear(np.clip(decode(x) @ MACHADO_2009[kind].T, 0, 1) if kind else decode(x))
              for x in (a, b))
    return 100 * np.linalg.norm(pa[:, None] - pb[None], axis=-1)


# ── the palette ─────────────────────────────────────────────────────────────────────────────────

# SkillCorner's grey scale, read off their stylesheet
GREYS = {25: "#f9f9f9", 50: "#f2f2f2", 100: "#e8e8e8", 200: "#cfcfcf", 300: "#b8b8b8",
         400: "#9e9e9e", 500: "#878787", 600: "#6e6e6e", 700: "#575757", 800: "#3d3d3d",
         900: "#252525", 950: "#121212"}
INKS = (GREYS[25], GREYS[950])
# Colour by meaning: each meaning lists the roles, the layers' style tokens, that draw in its colour
MEANINGS = {
    "safe": ("accent", "space"),
    "danger": ("pressure", "dangerous_space", "obso", "offside_position", "shots"),
    "focus": ("options", "line_breaks", "offside_line", "vision"),
    "neutral": ("runs", "cover", "marking", "phase", "move"),
}
ROLES = {role: meaning for meaning, roles in MEANINGS.items() for role in roles}
# The thresholds of the dataviz palette validator, calibrated to Machado 2009 at severity 1: any two
# meanings apart by CVD_TARGET for protan and deutan readers, never under CVD_FLOOR, and by
# NORMAL_FLOOR in normal vision. A mark reads on its surface at WCAG 2.1's 3:1 for graphical
# objects (SC 1.4.11).
CVD_TARGET, CVD_FLOOR, NORMAL_FLOOR, MARK_CONTRAST = 8.0, 6.0, 15.0, 3.0
# The hierarchy when layers combine: a secondary layer's colours this share of the way to the stage
MUTE = 0.5


@dataclass(frozen=True)
class Palette:
    """Every colour a renderer draws with, by what it is for.

    stage, panel, chip  the background, the panels and legends on it, the chips in the header
    ink, mute, rule     text, secondary text, and rules and pitch markings
    turf, turf_dark     the 3D pitch's two mowing greens
    lines               the 2D pitch's lines; None takes the faintest grey that holds 3:1 on the
                        stage, and chalk on the turf (`trackviz.viz.pitch`)
    meanings            each meaning's colour (MEANINGS), which every role it lists draws in
    display, text       font families, in order of preference; `title_italic` slants titles
    fade                how far toward the stage a secondary layer's colours have moved, 0 for the
                        layer at full strength (`muted`); a faded palette draws no casings
    """

    name: str
    mode: Mode
    stage: str
    panel: str
    chip: str
    ink: str
    mute: str
    rule: str
    meanings: Mapping[str, str]
    turf: str = "#467f37"
    turf_dark: str = "#3d7132"
    lines: str | None = None
    display: tuple[str, ...] = ("Chakra Petch", "Inter")
    text: tuple[str, ...] = ("Inter",)
    title_italic: bool = False
    fade: float = 0.0

    def __post_init__(self) -> None:
        if set(self.meanings) != set(MEANINGS):
            raise KeyError(f"a palette names every meaning and only those: {', '.join(MEANINGS)}")
        srgb([getattr(self, f.name) for f in fields(self) if f.type == "str" and f.name != "name"]
             + list(self.meanings.values()) + ([self.lines] if self.lines else []))

    def __getitem__(self, key: str) -> str:
        """The colour of a meaning, or of a role, which is its meaning's."""
        if key not in MEANINGS and key not in ROLES:
            raise KeyError(f"no role or meaning {key!r}: meanings {', '.join(MEANINGS)}; roles "
                           f"{', '.join(ROLES)}")
        return self.meanings[ROLES.get(key, key)]

    @property
    def roles(self) -> dict[str, str]:
        """Each role's colour, its meaning's."""
        return {r: self.meanings[m] for r, m in ROLES.items()}

    def tone(self, color: str) -> str:
        """A colour from outside the palette, a kit's shirt say, as this palette draws its own: as
        given, or on a faded palette moved as far toward the stage as they are."""
        return mix(color, self.stage, self.fade) if self.fade else color

    @property
    def surfaces(self) -> dict[str, str]:
        """What layers are drawn on: the stage, the panels and the turf's two greens, which a
        figure of either mode can take (`trackviz.viz.canvas.figure`'s `turf`)."""
        return {"stage": self.stage, "panel": self.panel, "turf": self.turf,
                "turf_dark": self.turf_dark}


def _surfaces(mode: Mode) -> dict[str, str]:
    g = GREYS
    if mode == "dark":
        return dict(stage=g[950], panel=g[900], chip=g[800], ink=g[50], mute=g[400], rule=g[700])
    return dict(stage="#ffffff", panel=g[50], chip=g[100], ink=g[950], mute=g[600], rule=g[200])


# Each preset's meaning colours, for both modes, the neutral the mode's ink; a mark under 3:1 on a
# surface takes a casing in the ink (`casing`), so a layer is one colour everywhere. trackviz's,
# chosen among four candidates (docs/research/checks/palette_candidates.py, which says why each);
# skillcorner's, skillcornerviz 1.2.2's Digital Pitch green, red at 20% shadow and blue at 80% tint
# (utils/skillcorner_colors.py, MIT).
PRESETS = {
    "trackviz": {"safe": "#3cfe6c", "danger": "#f05465", "focus": "#3480fc"},
    "skillcorner": {"safe": "#32fe6b", "danger": "#e51717", "focus": "#7281fb"},
}
FONTS = {"trackviz": {}, "skillcorner": {"display": ("Shentox", "Chakra Petch", "Inter"),
                                         "title_italic": True}}


def palette(name: str = "trackviz", mode: Mode = "dark", *,
            display: str | Sequence[str] | None = None, text: str | Sequence[str] | None = None,
            title_italic: bool | None = None, **colours: str) -> Palette:
    """A preset ("trackviz" or "skillcorner") in a mode, with any colour replaced by keyword: a
    surface (stage="#0b1d33"), a meaning (danger="#ff2d2d"), which every role it lists takes, or
    the pitch's lines (lines="#ffffff").
    The neutral takes the mode's ink of INKS, grey 25 on the dark stage and grey 950 on the light.
    `display` and `text` replace the preset's font families, one or several in order of preference,
    and `title_italic` whether titles slant. skillcorner's display face, Shentox, is commercial
    (emtype's EULA) and does not ship: it is used where installed, with Chakra Petch standing in.
    A palette that no longer passes `check` is returned all the same, with a warning that says
    which pairs fail."""
    if name not in PRESETS or mode not in ("dark", "light"):
        raise KeyError(f"no preset {name!r} in mode {mode!r}: presets {', '.join(PRESETS)}, "
                       "modes dark and light")
    base = _surfaces(mode)
    meanings = PRESETS[name] | {"neutral": INKS[0] if mode == "dark" else INKS[1]}
    own = ("turf", "turf_dark", "lines")
    unknown = sorted(set(colours) - set(base) - set(meanings) - set(own))
    if unknown:
        roles = "".join(f"; {r} is a role, coloured by its meaning, {ROLES[r]}"
                        for r in unknown if r in ROLES)
        raise KeyError(f"no colour called {', '.join(unknown)}: surfaces {', '.join(base)}, "
                       f"{', '.join(own)}; meanings {', '.join(MEANINGS)}{roles}")
    fonts = dict(FONTS[name])
    for kind, families in (("display", display), ("text", text)):
        if families is not None:
            fonts[kind] = (families,) if isinstance(families, str) else tuple(families)
            if not fonts[kind] or not all(isinstance(f, str) and f for f in fonts[kind]):
                raise ValueError(f"{kind} takes one font family or several, in order of preference")
    if title_italic is not None:
        fonts["title_italic"] = title_italic
    out = Palette(name, mode, **(base | {k: v for k, v in colours.items() if k in base}),
                  meanings={m: colours.get(m, meanings[m]) for m in MEANINGS},
                  **{k: colours[k] for k in own if k in colours}, **fonts)
    if colours and not (report := check(out)).ok:
        warnings.warn(f"palette {name} ({mode}) with your colours: {'; '.join(report.failures)}",
                      stacklevel=2)
    return out


def mix(color: str, toward: str, share: float) -> str:
    """`color` moved `share` of the way to `toward` along a straight line in OKLab."""
    a, b = oklab([color, toward])
    return to_hex(oklab_to_linear(a + share * (b - a)))[0]


def over(color: str, alpha: float, under: str) -> str:
    """`color` at `alpha` laid over `under`, blended in sRGB as the canvas composes it, as hex."""
    seen = alpha * srgb([color])[0] + (1 - alpha) * srgb([under])[0]
    return "#" + "".join(f"{round(c * 255):02x}" for c in seen)


def muted(p: Palette, share: float = MUTE) -> Palette:
    """The palette a secondary layer is drawn in when layers combine: every meaning's colour
    `share` of the way to the stage and no casings, so it recedes behind the one drawn at full
    strength, whose marks keep theirs."""
    return replace(p, meanings={m: mix(c, p.stage, share) for m, c in p.meanings.items()},
                   fade=share)


# ── the check ───────────────────────────────────────────────────────────────────────────────────

def casing(color: str, surface: str) -> str | None:
    """The ink a mark of `color` is outlined in to read on `surface`: None when it holds 3:1 on
    its own, else whichever ink holds 3:1 against both, the more contrasting first."""
    if contrast(color, surface) >= MARK_CONTRAST:
        return None
    inks = sorted(INKS, key=lambda i: -contrast(color, i))
    for ink in inks:
        if contrast(color, ink) >= MARK_CONTRAST and contrast(ink, surface) >= MARK_CONTRAST:
            return ink
    raise ValueError(f"{color} reads on {surface} neither alone nor in a casing of "
                     f"{' or '.join(INKS)}")


@dataclass(frozen=True)
class Report:
    """What `check` measured: per pair of meanings, the OKLab ΔE × 100 for normal vision and for
    each deficiency; per meaning and surface, the contrast and the casing it needs; per meaning,
    its ΔE from the nearer of the turf's greens for each reader, which a field drawn on the turf
    has to show with no casing; and every failure and warning, in words."""

    pairs: dict[tuple[str, str], dict[str, float]]
    marks: dict[tuple[str, str], tuple[float, str | None]]
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    turf: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def __str__(self) -> str:
        rows = [f"{a:17s} {b:17s} " + " ".join(f"{k} {v:5.1f}" for k, v in d.items())
                for (a, b), d in self.pairs.items()]
        rows += [f"{m:17s} {'turf':17s} " + " ".join(f"{k} {v:5.1f}" for k, v in d.items())
                 for m, d in self.turf.items()]
        rows += [f"{r:17s} on {s:9s} {c:5.2f}:1" + (f", cased in {ink}" if ink else "")
                 for (r, s), (c, ink) in self.marks.items()]
        rows += [f"FAIL {f}" for f in self.failures] + [f"WARN {w}" for w in self.warnings]
        return "\n".join(rows)


def check(p: Palette) -> Report:
    """Whether `p` reads for everyone: every two meanings apart under protanopia and deuteranopia
    (CVD_TARGET, CVD_FLOOR; tritanopia is reported) and in normal vision (NORMAL_FLOOR), since any
    layers can be on together, every meaning legible on every surface, alone or in its casing, and
    the pitch's lines, when given, at MARK_CONTRAST on the stage and the turf. Roles that share a
    meaning share its colour, so no pair of them is measured. Each meaning's distance from the
    turf is reported, and warned of under CVD_TARGET for a colour-blind reader without failing,
    since a field on the turf takes no casing and the turf is an option of the figure."""
    names, colors = list(p.meanings), list(p.meanings.values())
    normal = delta_e(colors, colors)
    sim = {k: delta_e(colors, colors, k) for k in CVD}
    pairs, failures, warns = {}, [], []
    for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
        d = {"normal": normal[i, j]} | {k: sim[k][i, j] for k in CVD}
        pairs[(a, b)] = d
        if d["normal"] < NORMAL_FLOOR:
            failures.append(f"{a} and {b} {d['normal']:.1f} apart in normal vision, under "
                            f"{NORMAL_FLOOR:g}")
        worst = min(d["protan"], d["deutan"])
        if worst < CVD_FLOOR:
            failures.append(f"{a} and {b} {worst:.1f} apart for a colour-blind reader, under "
                            f"{CVD_FLOOR:g}")
        elif worst < CVD_TARGET:
            warns.append(f"{a} and {b} {worst:.1f} apart for a colour-blind reader, under the "
                         f"{CVD_TARGET:g} target: give them a second cue, a label or a shape")
    marks = {}
    for m, c in p.meanings.items():
        for s, bg in p.surfaces.items():
            try:
                marks[(m, s)] = (contrast(c, bg), casing(c, bg))
            except ValueError as e:
                failures.append(str(e))
    for s in ("stage", "turf"):
        if p.lines and (c := contrast(p.lines, p.surfaces[s])) < MARK_CONTRAST:
            failures.append(f"the pitch's lines {c:.2f}:1 on the {s}, under {MARK_CONTRAST:g}:1")
    greens = [p.turf, p.turf_dark]
    turf = {m: {k: float(delta_e([c], greens, None if k == "normal" else k).min())
                for k in ("normal", *CVD)} for m, c in p.meanings.items()}
    for m, d in turf.items():
        if (worst := min(d["protan"], d["deutan"])) < CVD_TARGET:
            warns.append(f"{m} {worst:.1f} from the turf for a colour-blind reader, under the "
                         f"{CVD_TARGET:g} target: a field of it on the turf barely shows")
    return Report(pairs, marks, failures, warns, turf)


# ── colour maps ─────────────────────────────────────────────────────────────────────────────────

CHROMA_FLOOR = 0.10    # OKLCh chroma under which a colour reads as grey (the dataviz validator's)
DIVERGING_FALLBACK = {"dark": "berlin", "light": "vik"}


def ramp(stops: Sequence[str], n: int = 256) -> np.ndarray:
    """(n, 3) sRGB in [0, 1], straight lines in OKLab through `stops` at equal spacing, so equal
    steps of the data are equal steps of perceived colour along each stretch."""
    ok = oklab(stops)
    t = np.linspace(0, len(stops) - 1, n)
    k = np.minimum(t.astype(int), len(stops) - 2)
    mixed = ok[k] + (t - k)[:, None] * (ok[k + 1] - ok[k])
    return encode(oklab_to_linear(mixed))


EVEN_SAMPLES = 4097     # how finely a map is built before `even` resamples it; odd, so 0.5 is a row
EVEN_PASSES = 6         # `even`'s corrections on the rows themselves (see `spread`)


def even(table: np.ndarray, under: str, n: int = 256, centre: bool = False) -> np.ndarray:
    """(n, 4) RGBA: a finely built RGBA `table`, its rows equally spaced from 0 to 1, resampled
    along its own colours so that, laid over `under`, every step between two rows is the same
    CIEDE2000 difference, the uniform map Crameri et al. (2020) measure; with `centre`, each half
    from the middle outwards, so what sits at 0.5 stays there. The ends stay where they are. A
    table, or with `centre` a half, that does not change at all over `under` keeps its rows'
    spacing; inside one that does, a part that does not change takes no step, since every step is
    the same difference."""
    u = np.linspace(0, 1, len(table))
    bg = srgb([under])[0]

    def rows(at: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(at, u, table[:, k]) for k in range(4)], 1)

    def seen(at: np.ndarray) -> np.ndarray:
        r = rows(at)
        return lab_rgb(r[:, 3:] * r[:, :3] + (1 - r[:, 3:]) * bg)

    def spread(start: float, end: float, share: np.ndarray) -> np.ndarray:
        """Where, from `start` to `end`, each `share` (ascending, 0 to 1) of the run's CIEDE2000
        length is reached: by the length of the fine table first, then corrected on the rows
        themselves, since where a map turns in colour a long step measures less than the short
        ones it spans."""
        fine = np.linspace(start, end, len(table))
        lab = seen(fine)
        d = ciede2000(lab[:-1], lab[1:])
        if d.sum() == 0:
            return start + share * (end - start)
        at = np.interp(share, np.r_[0.0, np.cumsum(d)] / d.sum(), fine)
        for _ in range(EVEN_PASSES):
            lab = seen(at)
            d = ciede2000(lab[:-1], lab[1:])
            at = np.interp(share, share[0] + (share[-1] - share[0]) * np.r_[0.0, np.cumsum(d)]
                           / d.sum(), at)
        return at

    v = np.linspace(0, 1, n)
    if not centre:
        return rows(spread(0.0, 1.0, v))
    left = spread(0.5, 0.0, np.r_[0.0, (1 - 2 * v[v < 0.5])[::-1]])[1:][::-1]
    out = 2 * v[v >= 0.5] - 1
    right = spread(0.5, 1.0, out) if out[0] == 0 else spread(0.5, 1.0, np.r_[0.0, out])[1:]
    return rows(np.r_[left, right])


def sequential(color: str, p: Palette, n: int = 256) -> np.ndarray:
    """A one-team or one-layer quantity: from the stage, nothing, to `color`, everything."""
    return ramp([p.stage, color], n)


def team_ends(left: str, right: str, p: Palette) -> tuple[str, str] | None:
    """Two team colours moved to one OKLCh lightness, each keeping its hue and as much of its
    chroma as sRGB has room for there, so neither team looks stronger by its kit; None when no
    lightness leaves both usable.

    Usable means both at CHROMA_FLOOR or more, both at 3:1 on the stage, and the pair apart by
    the check's NORMAL_FLOOR and CVD_TARGET. Of the lightness levels that are, the one that keeps
    the duller of the two most vivid is taken, the nearer the two kits' mean on a tie: a sky blue
    and a yellow meet where the yellow is still yellow and the blue still blue."""
    lch = oklch([left, right])
    best = None
    for level in np.arange(0.30, 0.955, 0.01):
        ends = [from_oklch(level, c, h) for _, c, h in lch]
        chroma = oklch(ends)[:, 1].min()
        if (chroma < CHROMA_FLOOR or min(contrast(e, p.stage) for e in ends) < MARK_CONTRAST
                or delta_e(ends[:1], ends[1:])[0, 0] < NORMAL_FLOOR
                or min(delta_e(ends[:1], ends[1:], k)[0, 0] for k in ("protan", "deutan"))
                < CVD_TARGET):
            continue
        key = (round(chroma, 3), -abs(level - lch[:, 0].mean()))
        if best is None or key > best[0]:
            best = (key, (ends[0], ends[1]))
    return best[1] if best else None


def diverging(left: str, right: str, p: Palette, n: int = 256) -> np.ndarray:
    """A two-team quantity, `left` at 0, the stage at 0.5 where neither leads, `right` at 1, both
    arms at one lightness (`team_ends`). Where the kits leave no usable pair, the mode's Crameri
    map is drawn instead, since team colours would mislead there: DIVERGING_FALLBACK, berlin dark
    in the middle and vik light, so its neutral sits near the mode's stage."""
    ends = team_ends(left, right, p)
    if ends is None:
        return crameri(DIVERGING_FALLBACK[p.mode], n)
    return ramp([ends[0], p.stage, ends[1]], n)


def crameri(name: str, n: int = 256) -> np.ndarray:
    """(n, 3) sRGB of one of Crameri's Scientific colour maps 8.0, as cmcrameri ships them."""
    table = np.loadtxt(files("cmcrameri") / "cmaps" / f"{name}.txt")
    x = np.linspace(0, 1, len(table))
    return np.stack([np.interp(np.linspace(0, 1, n), x, table[:, i]) for i in range(3)], 1)


def colormap(table: np.ndarray, name: str = "trackviz") -> Colormap:
    """A matplotlib colormap of a (n, 3) table."""
    from matplotlib.colors import ListedColormap
    return ListedColormap(table, name=name)


# ── the comet ───────────────────────────────────────────────────────────────────────────────────

# A path is the viewer's comet (page.html, ribbonMaterial and buildRuns): its width in metres and
# opacity from tail to head; an underlay, wider and at UNDER_SHARE of its opacity, where it does not
# read; the rest ahead faded, widening to a round end the head's width.
COMET_M, COMET_ALPHA = (0.05, 0.30), (0.05, 0.90)
UNDER_M, UNDER_SHARE = (0.14, 0.55), 0.45
AHEAD_ALPHA = (0.10, 0.35)
# a figure's few paths that are its point, BOLD times as wide and what comes next stronger, so they
# read at a quarter of the figure's size, where a trail behind every player does not (looked at)
BOLD, BOLD_AHEAD_ALPHA = 2.5, (0.25, 0.60)
# A player's 2D token, a 17 pt node on the standard figure (`trackviz.viz.players`), and a disc
# mark as wide, in metres, so a layer can stop an arrow at the edge of the disc it ends on
TOKEN_M = 2.6


# ── type ────────────────────────────────────────────────────────────────────────────────────────

class TypeSpec(NamedTuple):
    """A kind of text: the palette's family it is set in ("display" or "text"), its weight, its
    size against the body, whether it is set in capitals, and its letter spacing in em."""

    family: str
    weight: int
    scale: float
    caps: bool
    tracking: float


# Each kind of text, as the viewer sets it (page.html) at a 13 px body
TYPE = {
    "title": TypeSpec("display", 700, 24 / 13, False, 0.01),
    "label": TypeSpec("display", 600, 12 / 13, False, 0.0),
    "chip": TypeSpec("display", 600, 11 / 13, True, 0.08),
    "body": TypeSpec("text", 400, 1.0, False, 0.0),
    "value": TypeSpec("text", 500, 1.0, False, 0.0),
    "caption": TypeSpec("text", 400, 11 / 13, False, 0.0),
}
FONT_FILES = ("ChakraPetch-Regular", "ChakraPetch-Medium", "ChakraPetch-SemiBold",
              "ChakraPetch-Bold", "ChakraPetch-SemiBoldItalic", "ChakraPetch-BoldItalic",
              "Inter-Regular", "Inter-Medium", "Inter-SemiBold")


def font_paths() -> list[str]:
    """The shipped fonts' files."""
    return [str(files("trackviz") / "fonts" / f"{f}.ttf") for f in FONT_FILES]


def register_fonts(*paths: str | Path) -> None:
    """Add the shipped fonts, and any font files given, to matplotlib's font manager; a file
    already there is not added again."""
    from matplotlib import font_manager
    known = {f.fname for f in font_manager.fontManager.ttflist}
    for path in (*font_paths(), *(str(Path(p).expanduser().resolve()) for p in paths)):
        if path not in known:
            font_manager.fontManager.addfont(path)


# ── the viewer ──────────────────────────────────────────────────────────────────────────────────


def css(p: Palette) -> str:
    """The palette as the CSS custom properties the 3D viewer's :root reads: the grey scale, the
    surfaces, the turf, each role (offside_line as --offside-line) and the two font stacks."""
    def stack(names: tuple[str, ...]) -> str:
        return ", ".join(f'"{n}"' for n in names) + ", sans-serif"
    tokens = {f"g{k}": v for k, v in GREYS.items()} | {
        k: getattr(p, k) for k in ("stage", "panel", "chip", "ink", "mute", "rule", "turf")}
    tokens |= {"turf-dark": p.turf_dark} | {r.replace("_", "-"): c for r, c in p.roles.items()}
    lines = [f"--{k}: {v};" for k, v in tokens.items()]
    lines += [f"--display: {stack(p.display)};", f"--body: {stack(p.text)};"]
    return "\n".join(lines)


def avoid(p: Palette) -> dict[str, str]:
    """What a goalkeeper's kit stands apart from besides the teams (`kitcolours.keepers`):
    every layer's colour by its meaning, and the turf."""
    return dict(p.meanings) | {"turf": p.turf, "turf_dark": p.turf_dark}
