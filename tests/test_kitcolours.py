"""kitcolours.py: the kit from the match sheet, the default pair for a sheet with none, the
goalkeepers chosen per match and their gloves' colours, with nothing of torch. The colour maths is
test_style.py's."""
import itertools
import subprocess
import sys

import pytest

from conftest import requires_data
from trackviz import kitcolours, style
from trackviz.io.skillcorner import match_ids, read_match

# what the renderers paint over the pitch, the `avoid` a keeper stands apart from
LAYERS = style.avoid(style.palette())


def _sheet_kit(shirt, number):
    return kitcolours.Kit.from_sheet({"jersey_color": shirt, "number_color": number})


def test_the_sheet_gives_the_shirt_and_its_number_and_the_rest_is_declared():
    k = _sheet_kit("#60afff", "#0000a0")
    assert (k.shirt, k.number, k.trim) == ("#60afff", "#0000a0", "#0000a0")
    assert k.shorts != k.shirt and k.socks != k.shirt
    assert "match sheet" in k.source and "shade of the shirt" in k.source
    assert k.gloves is None and k.palm is None and k.strap is None


def test_the_keepers_are_the_pair_that_stays_furthest_from_everything():
    """No other ordered pair of PALETTE shirts keeps its closest reference, or the other keeper,
    further away than the pair `keepers` takes; counted with plain loops over every pair."""
    home, away = _sheet_kit("#60afff", "#0000a0"), _sheet_kit("#ffff00", "#ff0000")
    palette = style.lab(kitcolours.PALETTE)
    seen = style.lab(list(kitcolours.references(home, away, LAYERS).values()))
    reach = [min(style.ciede2000(c, s) for s in seen) for c in palette]
    apart = [[style.ciede2000(c, d) for d in palette] for c in palette]
    best = max(min(reach[a], reach[b], apart[a][b])
               for a, b in itertools.permutations(range(len(palette)), 2))
    got = kitcolours.keepers(home, away, LAYERS)
    a, b = (kitcolours.PALETTE.index(got[side].shirt) for side in ("home", "away"))
    assert min(reach[a], reach[b], apart[a][b]) == pytest.approx(best)


def test_a_keeper_wears_its_ink_on_number_trims_and_gloves():
    got = kitcolours.keepers(_sheet_kit("#60afff", "#0000a0"), _sheet_kit("#ffff00", "#ff0000"),
                             LAYERS)
    assert got["home"].shirt != got["away"].shirt
    for k in got.values():
        assert k.number == k.trim == k.gloves == k.palm and k.number in style.INKS
        assert style.contrast(k.shirt, k.number) == max(style.contrast(k.shirt, i)
                                                        for i in style.INKS)
        assert k.strap in style.INKS and k.strap != k.gloves      # the strap in the other ink
        assert "chosen for the match" in k.source and "strap" in k.source


def test_the_palette_has_no_colour_twice():
    assert len(set(kitcolours.PALETTE)) == len(kitcolours.PALETTE) > 2


def test_a_sheet_with_no_kit_takes_the_default_pair_and_says_so():
    """No other pair of DEFAULTS shirts keeps its closest layer colour, or the other shirt,
    further away than the pair `defaults` takes, counted with plain loops; `match_kits` gives it
    to a sheet with no kit, and the one team a sheet leaves without takes a default apart from
    the kit it gives the other, here the very colour that default would have been."""
    palette = style.lab(kitcolours.DEFAULTS)
    seen = style.lab(list(LAYERS.values()))
    reach = [min(style.ciede2000(c, s) for s in seen) for c in palette]

    def worst(a: int, b: int) -> float:
        return min(reach[a], reach[b], style.ciede2000(palette[a], palette[b]))

    got = kitcolours.defaults(LAYERS)
    a, b = (kitcolours.DEFAULTS.index(got[side].shirt) for side in ("home", "away"))
    assert worst(a, b) == pytest.approx(max(
        worst(i, j) for i, j in itertools.combinations(range(len(palette)), 2)))
    for k in got.values():
        assert "default" in k.source and k.number in style.INKS and k.gloves is None
    kits = kitcolours.match_kits({}, LAYERS)
    assert (kits["home"], kits["away"]) == (got["home"], got["away"])
    assert len({k.shirt for k in kits.values()}) == 4
    given = {"jersey_color": got["away"].shirt, "number_color": "#0000a0"}
    one = kitcolours.match_kits({"home_team_kit": given}, LAYERS)
    assert one["home"] == kitcolours.Kit.from_sheet(given) and "default" in one["away"].source
    shirts = style.lab([one["away"].shirt, given["jersey_color"]])
    # 33.4 here; with each of the sheets' shirts given instead, 29.8 at the least
    assert style.ciede2000(shirts[0], shirts[1]) > 30
    assert len({k.shirt for k in one.values()}) == 4


def test_kit_colours_need_no_torch():
    code = ("import sys, trackviz.kitcolours; "
            "print(any(m.split('.')[0] in ('torch', 'mhr', 'matplotlib') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@requires_data
def test_every_match_gets_two_keepers_from_its_sheet():
    """The sheets' hex colours come in either case (#CD0000, #FAF620); `match_kits` gives the four
    kits a renderer paints, the keepers the same as `keepers` chooses."""
    for match_id in match_ids():
        sheet = read_match(match_id).sheet
        home, away = (kitcolours.Kit.from_sheet(sheet[f"{side}_team_kit"])
                      for side in ("home", "away"))
        got = kitcolours.keepers(home, away, LAYERS)
        assert got["home"].shirt != got["away"].shirt and all(k.gloves for k in got.values())
        kits = kitcolours.match_kits(sheet, LAYERS)
        assert kits["home"] == home and kits["home keeper"] == got["home"]
