"""The kits' colours: each team's from the match sheet, and each match's goalkeepers chosen apart
from everything else on the pitch, with a default pair for a sheet that gives none. Every renderer
reads them, the 2D figure and the 3D viewer alike, so they need nothing of the avatars and nothing
of torch.

The colours default to the match sheet, which gives the shirt and its number (home_team_kit and
away_team_kit, docs/data_specs/fields.md, "Match sheet"). It gives nothing for shorts, socks, boots
or goalkeepers: shorts and socks take the shirt a shade darker and the boots are black. A match's
goalkeepers are chosen by `keepers`, in the colours furthest from both teams, from each other and
from what the renderers paint over the pitch (`trackviz.style.avoid`), with gloves on. `Kit.source`
says which is which. The sheet's colours are drawn as given, even a number that reads poorly on its
shirt, which docs/research/checks/kit_contrast.py flags under WCAG's 3:1 contrast ratio. Which part
of an avatar each colour paints is `trackviz.kit`'s.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .style import INKS, ciede2000, contrast, lab, lch_hex


@dataclass(frozen=True)
class Kit:
    """One team's colours, as hex strings, and where they came from. `gloves`, `palm` and `strap`
    are a goalkeeper's; None leaves the hands bare."""

    shirt: str
    shorts: str
    socks: str
    boots: str
    number: str
    trim: str
    source: str
    gloves: str | None = None
    palm: str | None = None
    strap: str | None = None

    @classmethod
    def from_colours(cls, shirt: str, number: str, source: str, gloves: str | None = None) -> Kit:
        """A kit from its shirt and number: the trims in the number's colour, shorts and socks a
        shade of the shirt, black boots. Gloves, if any, are one colour on the back and the latex
        palm, as a keeper's often are, and their strap whichever of INKS contrasts more with it."""
        strap = None if gloves is None else max(INKS, key=lambda c: contrast(gloves, c))
        return cls(shirt, _shade(shirt, 0.8), _shade(shirt, 0.92), "#161616", number, number,
                   source, gloves, gloves, strap)

    @classmethod
    def from_sheet(cls, kit: dict) -> Kit:
        """The match sheet's `home_team_kit` or `away_team_kit`: the shirt and its number, the
        trims in the number's colour, the rest derived from the shirt."""
        return cls.from_colours(kit["jersey_color"], kit["number_color"],
                                "shirt and number from the match sheet; trims the number's "
                                "colour; shorts and socks a shade of the shirt; boots black")


def _shade(color: str, factor: float) -> str:
    rgb = np.array([int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) * factor
    return "#" + "".join(f"{int(round(c)):02x}" for c in np.clip(rgb, 0, 255))


# A goalkeeper's candidate shirts: vivid colours (CIELCh chroma 70 and 90) every 15 degrees of hue
# at lightness 40 to 90, those that fit sRGB; no black, white or grey, and none darker, where the
# colours furthest from everything else are as dull as a kit.
PALETTE_LIGHTNESS, PALETTE_CHROMA, PALETTE_HUE_STEP = range(40, 91, 10), (70, 90), 15
PALETTE = tuple(c for lightness in PALETTE_LIGHTNESS for chroma in PALETTE_CHROMA
                for hue in range(0, 360, PALETTE_HUE_STEP)
                if (c := lch_hex(lightness, chroma, hue)))


def references(home: Kit, away: Kit, avoid: Mapping[str, str]) -> dict[str, str]:
    """What a goalkeeper has to stand apart from, by name: both teams' shirts, shorts and socks as
    they are drawn, then `avoid`, the colours the renderers paint over the pitch
    (`trackviz.style.avoid`)."""
    own = {f"{side} {part}": getattr(k, part)
           for side, k in (("home", home), ("away", away)) for part in ("shirt", "shorts", "socks")}
    return own | dict(avoid)


def keepers(home: Kit, away: Kit, avoid: Mapping[str, str]) -> dict[str, Kit]:
    """The two goalkeepers' kits of a match, {"home": ..., "away": ...}.

    Law 4 asks a goalkeeper for colours distinguishable from the other players; here also from the
    other keeper and from `avoid`. The pair of PALETTE shirts is taken that keeps the closest of
    `references` and of the other keeper furthest away in CIEDE2000, so the worst confusion is the
    smallest it can be; the pair has no order, so the home keeper takes the earlier of its two
    colours in PALETTE. The number and the gloves are whichever of `trackviz.style.INKS`, grey 25
    and 950, contrasts more with the shirt, which is above WCAG's 3:1 on any shirt.
    """
    shirts = _furthest(list(references(home, away, avoid).values()), PALETTE)
    return {side: _keeper(shirt) for side, shirt in zip(("home", "away"), shirts)}


def _furthest(seen: Sequence[str], candidates: Sequence[str]) -> tuple[str, str]:
    """The two of `candidates` whose closest colour, of `seen` and of each other, is furthest
    away in CIEDE2000, the earlier of the two first."""
    palette = lab(candidates)
    nearest = (ciede2000(palette[:, None], lab(seen)[None]).min(1) if len(seen)
               else np.full(len(candidates), np.inf))
    apart = ciede2000(palette[:, None], palette[None])
    worst = np.minimum(np.minimum.outer(nearest, nearest), apart)
    np.fill_diagonal(worst, -1)
    i, j = np.unravel_index(worst.argmax(), worst.shape)
    return candidates[i], candidates[j]


def _keeper(shirt: str) -> Kit:
    ink = max(INKS, key=lambda c: contrast(shirt, c))
    return Kit.from_colours(shirt, ink, "shirt chosen for the match, apart from both teams, the "
                            "other keeper and the layers; number and gloves in whichever ink "
                            "contrasts, the gloves' strap in the other; trims the number's "
                            "colour; shorts and socks a shade of the shirt; boots black",
                            gloves=ink)


# A team's candidate shirts where the sheet gives no kit, as a provider's read through kloppy gives
# none: the keepers' vivid hues at mid lightness, set by eye on the dark stage and the light one
DEFAULT_LIGHTNESS = (50, 60, 70)
DEFAULTS = tuple(c for lightness in DEFAULT_LIGHTNESS for chroma in PALETTE_CHROMA
                 for hue in range(0, 360, PALETTE_HUE_STEP)
                 if (c := lch_hex(lightness, chroma, hue)))


def defaults(avoid: Mapping[str, str]) -> dict[str, Kit]:
    """The two teams' kits for a sheet that gives none: the pair of DEFAULTS furthest from
    `avoid`, what the renderers paint over the pitch, and from each other, so no default shirt
    reads as a layer's colour; each numbered in whichever of `trackviz.style.INKS` contrasts
    more."""
    return {side: Kit.from_colours(
        shirt, max(INKS, key=lambda c: contrast(shirt, c)),
        "shirt the package's default, the sheet giving none, apart from the other team and "
        "the layers; number in whichever ink contrasts; trims the number's colour; shorts and "
        "socks a shade of the shirt; boots black")
        for side, shirt in zip(("home", "away"), _furthest(list(avoid.values()), DEFAULTS))}


def match_kits(sheet: dict, avoid: Mapping[str, str]) -> dict[str, Kit]:
    """A match's four kits from its sheet: {"home", "away", "home keeper", "away keeper"}, the
    keepers chosen apart from both teams and from `avoid`. A team the sheet gives no kit takes
    its default (`defaults`), apart also from the kit the sheet gives the other team, and its
    `source` says so."""
    teams = {side: Kit.from_sheet(kit) for side in ("home", "away")
             if (kit := sheet.get(f"{side}_team_kit"))}
    if len(teams) < 2:
        worn = {f"{side} {part}": getattr(kit, part) for side, kit in teams.items()
                for part in ("shirt", "shorts", "socks")}
        teams = defaults(dict(avoid) | worn) | teams
    keeper = keepers(teams["home"], teams["away"], avoid)
    return teams | {f"{side} keeper": k for side, k in keeper.items()}
