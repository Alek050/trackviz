"""style.py: the colour science against its references, the presets against the check, the colour
maps, the fonts and the viewer's tokens."""
import itertools
import subprocess
import sys
import warnings
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from trackviz import style

# Sharma, Wu & Dalal (2005), supplementary test data: L1 a1 b1 L2 a2 b2 and the CIEDE2000, 34 pairs
# (hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt)
SHARMA = """
50.0000   2.6772 -79.7751  50.0000   0.0000 -82.7485   2.0425
50.0000   3.1571 -77.2803  50.0000   0.0000 -82.7485   2.8615
50.0000   2.8361 -74.0200  50.0000   0.0000 -82.7485   3.4412
50.0000  -1.3802 -84.2814  50.0000   0.0000 -82.7485   1.0000
50.0000  -1.1848 -84.8006  50.0000   0.0000 -82.7485   1.0000
50.0000  -0.9009 -85.5211  50.0000   0.0000 -82.7485   1.0000
50.0000   0.0000   0.0000  50.0000  -1.0000   2.0000   2.3669
50.0000  -1.0000   2.0000  50.0000   0.0000   0.0000   2.3669
50.0000   2.4900  -0.0010  50.0000  -2.4900   0.0009   7.1792
50.0000   2.4900  -0.0010  50.0000  -2.4900   0.0010   7.1792
50.0000   2.4900  -0.0010  50.0000  -2.4900   0.0011   7.2195
50.0000   2.4900  -0.0010  50.0000  -2.4900   0.0012   7.2195
50.0000  -0.0010   2.4900  50.0000   0.0009  -2.4900   4.8045
50.0000  -0.0010   2.4900  50.0000   0.0010  -2.4900   4.8045
50.0000  -0.0010   2.4900  50.0000   0.0011  -2.4900   4.7461
50.0000   2.5000   0.0000  50.0000   0.0000  -2.5000   4.3065
50.0000   2.5000   0.0000  73.0000  25.0000 -18.0000  27.1492
50.0000   2.5000   0.0000  61.0000  -5.0000  29.0000  22.8977
50.0000   2.5000   0.0000  56.0000 -27.0000  -3.0000  31.9030
50.0000   2.5000   0.0000  58.0000  24.0000  15.0000  19.4535
50.0000   2.5000   0.0000  50.0000   3.1736   0.5854   1.0000
50.0000   2.5000   0.0000  50.0000   3.2972   0.0000   1.0000
50.0000   2.5000   0.0000  50.0000   1.8634   0.5757   1.0000
50.0000   2.5000   0.0000  50.0000   3.2592   0.3350   1.0000
60.2574 -34.0099  36.2677  60.4626 -34.1751  39.4387   1.2644
63.0109 -31.0961  -5.8663  62.8187 -29.7946  -4.0864   1.2630
61.2901   3.7196  -5.3901  61.4292   2.2480  -4.9620   1.8731
35.0831 -44.1164   3.7933  35.0232 -40.0716   1.5901   1.8645
22.7233  20.0904 -46.6940  23.0331  14.9730 -42.5619   2.0373
36.4612  47.8580  18.3852  36.2715  50.5065  21.2231   1.4146
90.8027  -2.0831   1.4410  91.1528  -1.6435   0.0447   1.4441
90.9257  -0.5406  -0.9208  88.6381  -0.8985  -0.7239   1.5381
 6.7747  -0.2908  -2.4247   5.8714  -0.0985  -2.2286   0.6377
 2.0776   0.0795  -1.1350   0.9033  -0.0636  -0.5514   0.9082
"""
# the 3D viewer's layer colours before the check, the control the check has to catch
BEFORE = {"accent": "#22e067", "options": "#f7b500", "pressure": "#e5484d", "runs": "#f9f9f9",
          "offside_line": "#22d3ee", "offside_position": "#e879f9", "vision": "#a78bfa"}
PRESETS = [(n, m) for n in style.PRESETS for m in ("dark", "light")]


def _random_hex(n, seed=0):
    rgb = np.random.default_rng(seed).integers(0, 256, (n, 3))
    return ["#" + "".join(f"{v:02x}" for v in c) for c in rgb]


def test_ciede2000_reproduces_the_published_pairs():
    """All 34 of Sharma, Wu & Dalal's, both ways round: they hold the achromatic pairs, the hue
    difference near 180 degrees and the blue region's rotation term."""
    pairs = np.array(SHARMA.split(), float).reshape(-1, 7)
    assert len(pairs) == 34
    for p, q, expected in zip(pairs[:, :3], pairs[:, 3:6], pairs[:, 6]):
        assert style.ciede2000(p, q) == pytest.approx(expected, abs=5e-5)
        assert style.ciede2000(q, p) == pytest.approx(expected, abs=5e-5)


def test_lab_and_contrast_read_known_colours():
    """White, black and sRGB red in CIELAB as colour libraries report them; WCAG's 21:1 for black on
    white and 4.54:1 for #767676, the lightest grey that holds 4.5:1 on white; and a pair's
    CIEDE2000 as colour-science 0.4.7 computes it, 6.65."""
    white, black, red = style.lab(["#ffffff", "#000000", "#ff0000"])
    assert white == pytest.approx([100, 0, 0], abs=0.01)
    assert black == pytest.approx([0, 0, 0], abs=0.01)
    assert red == pytest.approx([53.24, 80.09, 67.20], abs=0.01)
    assert style.contrast("#000000", "#ffffff") == pytest.approx(21)
    assert style.contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.005)
    assert style.ciede2000(*style.lab(["#e056fd", "#e879f9"])) == pytest.approx(6.65, abs=0.005)


def test_lch_hex_is_the_colour_asked_for_or_none():
    """A CIELCh colour comes back as asked, to the rounding of 8 bits; one sRGB has no room for (a
    dark, vivid yellow) is None."""
    for lightness, chroma, hue in ((60, 70, 30), (45, 70, 290), (85, 70, 100)):
        ab = chroma * np.array([np.cos(np.radians(hue)), np.sin(np.radians(hue))])
        got = style.lab([style.lch_hex(lightness, chroma, hue)])[0]
        assert style.ciede2000(got, np.r_[lightness, ab]) < 1
    assert style.lch_hex(40, 90, 100) is None


@pytest.mark.filterwarnings("ignore:.*tritanomaly")
def test_colour_science_agrees_with_colour_science():
    """OKLab, CIELAB and Machado 2009's matrices against colour-science 0.4.7 on 200 random
    colours. colour-science takes sRGB to XYZ by its own matrix, so they part by under 2e-4 in
    OKLab and 0.03 in CIELAB."""
    colour = pytest.importorskip("colour")
    hexes = _random_hex(200)
    xyz = colour.sRGB_to_XYZ(style.srgb(hexes))
    assert np.abs(style.oklab(hexes) - colour.XYZ_to_Oklab(xyz)).max() < 2e-4
    assert np.abs(style.lab(hexes) - colour.XYZ_to_Lab(xyz)).max() < 0.03
    for kind, name in (("protan", "Protanomaly"), ("deutan", "Deuteranomaly"),
                       ("tritan", "Tritanomaly")):
        assert np.array_equal(style.MACHADO_2009[kind], colour.matrix_cvd_Machado2009(name, 1))


def test_delta_e_matches_the_dataviz_validator():
    """Two of the viewer's former colours, the vision's violet and the offside positions' magenta,
    as the dataviz skill's validate_palette.js measured them: 10.9 in normal vision and 0.4 for a
    protan reader."""
    a, b = [BEFORE["vision"]], [BEFORE["offside_position"]]
    assert style.delta_e(a, b)[0, 0] == pytest.approx(10.9, abs=0.05)
    assert style.delta_e(a, b, "protan")[0, 0] == pytest.approx(0.4, abs=0.05)


def test_oklch_round_trips_and_keeps_lightness_and_hue_out_of_gamut():
    for c in _random_hex(50, 1):
        assert style.from_oklch(*style.oklch([c])[0]) == c
    L, C, h = 0.6, 0.4, 150                    # no sRGB green is that saturated
    got = style.oklch([style.from_oklch(L, C, h)])[0]
    assert got[0] == pytest.approx(L, abs=0.003) and got[2] == pytest.approx(h, abs=0.5)
    assert got[1] < C


def test_every_preset_passes_its_check():
    """Every pair clears the target, and the only warning is the red's against the turf for a
    colour-blind reader: trackviz's over the floor, skillcorner's under it."""
    for name, mode in PRESETS:
        report = style.check(style.palette(name, mode))
        assert report.ok, (name, mode, report.failures)
        assert [w.split()[0] for w in report.warnings] == ["danger"], report.warnings
        assert "from the turf" in report.warnings[0]
    turf = style.check(style.palette()).turf["danger"]
    assert min(turf["protan"], turf["deutan"]) == pytest.approx(6.38, abs=0.005)


def test_the_turf_is_measured_in_either_mode():
    """A figure of either mode can sit on the turf, so the light mode's marks are read on it too,
    and every meaning's distance from the nearer of its two greens is reported for each reader."""
    report = style.check(style.palette("trackviz", "light"))
    assert {s for _, s in report.marks} == {"stage", "panel", "turf", "turf_dark"}
    assert set(report.turf) == set(style.MEANINGS)
    assert all(set(d) == {"normal", *style.CVD} for d in report.turf.values())
    assert report.marks[("neutral", "turf")] == (pytest.approx(3.882, abs=5e-4), None)


def test_the_check_catches_the_viewers_former_colours():
    """The control, the viewer's colours before the check with its offside magenta as the colour
    of danger: the vision's violet as what takes no side merges with the magenta for a protan
    reader, and the options' amber sits under the target beside the green."""
    with pytest.warns(UserWarning, match="danger and focus 0.4"):
        p = style.palette(safe=BEFORE["accent"], danger=BEFORE["offside_position"],
                          focus=BEFORE["vision"])
    assert not style.check(p).ok
    report = style.check(style.palette(safe=BEFORE["accent"], focus=BEFORE["options"]))
    assert any(w.startswith("safe and focus 7.1") for w in report.warnings)


def test_every_two_meanings_are_checked_and_roles_share_a_colour_only_by_meaning():
    """Any layers can be on together, so every pair of meanings is measured; two roles draw in
    one colour exactly when they mean the same, the offside positions in the pressure's red and
    the offside line in the passing options' blue."""
    p = style.palette()
    assert sorted(style.check(p).pairs) == sorted(itertools.combinations(style.MEANINGS, 2))
    for a, b in itertools.combinations(style.ROLES, 2):
        assert (p[a] == p[b]) == (style.ROLES[a] == style.ROLES[b]), (a, b)
    assert p["offside_position"] == p["pressure"] == p["danger"]
    assert p["offside_line"] == p["options"] == p["vision"] == p["focus"]
    assert p["space"] == p["accent"] == p["safe"] and p["cover"] == p["runs"] == style.INKS[0]


def test_no_meaning_shares_a_colour_and_every_mark_reads_on_every_surface():
    for name, mode in PRESETS:
        p = style.palette(name, mode)
        assert len(set(p.meanings.values())) == len(style.MEANINGS)
        for (meaning, surface), (ratio, ink) in style.check(p).marks.items():
            bg = p.surfaces[surface]
            assert ratio >= style.MARK_CONTRAST or (
                style.contrast(p[meaning], ink) >= 3 and style.contrast(ink, bg) >= 3)


def test_a_muted_palette_sits_halfway_to_the_stage_and_draws_no_casings():
    """Every meaning moves to the midpoint of the straight OKLab line to the stage, a colour from
    outside the palette moves the same way, and the palette at full strength leaves it alone."""
    p = style.palette()
    m = style.muted(p)
    assert m.fade == style.MUTE and p.fade == 0 and p.tone("#ffff00") == "#ffff00"
    for meaning, colour in p.meanings.items():
        half = style.oklab([colour]) + style.MUTE * (style.oklab([p.stage]) - style.oklab([colour]))
        assert np.abs(style.oklab([m[meaning]]) - half).max() < 0.004, meaning
    assert m.tone("#ffff00") == style.mix("#ffff00", p.stage, style.MUTE)
    assert style.mix("#e5484d", "#121212", 0.0) == "#e5484d"
    assert style.mix("#e5484d", "#121212", 1.0) == "#121212"


def test_casing_takes_the_ink_that_reads():
    assert style.casing("#ffffff", "#121212") is None
    assert style.casing("#e19000", "#ffffff") == style.INKS[1]
    assert style.casing("#e51717", "#467f37") == style.INKS[0]
    with pytest.raises(ValueError, match="neither alone nor"):
        style.casing("#585858", "#a0a0a0")


def test_a_palette_takes_any_colour_and_refuses_what_is_not_one():
    p = style.palette("trackviz", "light", stage="#fdfdf8", focus="#ff8c00", danger="#ff2d2d")
    assert (p.stage, p["options"], p.mode) == ("#fdfdf8", "#ff8c00", "light")
    assert p["pressure"] == p["offside_position"] == p["obso"] == "#ff2d2d"
    with pytest.raises(KeyError, match="no colour called"):
        style.palette(focus_colour="#ff8c00")
    with pytest.raises(KeyError, match="pressure is a role, coloured by its meaning, danger"):
        style.palette(pressure="#ff2d2d")
    with pytest.raises(KeyError, match="options is a role, coloured by its meaning, focus"):
        style.palette(options="#ff8c00")
    with pytest.raises(KeyError, match="no role or meaning"):
        p["shadow"]
    with pytest.raises(ValueError, match="not a #rrggbb"):
        style.palette(focus="orange")
    with pytest.raises(KeyError, match="no preset"):
        style.palette("opta")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        style.palette("skillcorner", "dark")


def test_the_pitch_s_lines_take_a_colour_held_to_3_to_1_on_the_stage_and_the_turf():
    """None unless given, so the pitch picks its own grey; white reads on the dark stage and the
    turf; a dark grey does not on the stage and warns, as any colour of one's own that fails."""
    assert style.palette().lines is None
    p = style.palette("trackviz", "dark", lines="#ffffff")
    assert p.lines == "#ffffff" and style.check(p).ok
    with pytest.warns(UserWarning, match="pitch's lines .* on the stage"):
        style.palette("trackviz", "dark", lines="#252525")
    with pytest.raises(ValueError, match="not a #rrggbb"):
        style.palette(lines="white")


@pytest.mark.parametrize("name, display, italic", [
    ("trackviz", ("Chakra Petch", "Inter"), False),
    ("skillcorner", ("Shentox", "Chakra Petch", "Inter"), True)])
def test_a_preset_given_no_font_keeps_its_own(name, display, italic):
    for mode in ("dark", "light"):
        p = style.palette(name, mode)
        assert (p.display, p.text, p.title_italic) == (display, ("Inter",), italic)


def test_a_palette_takes_font_families_as_one_name_or_several_and_refuses_none():
    """The fonts leave the colours alone; an empty list, an empty name or a non-name fails."""
    p = style.palette("skillcorner", text="DejaVu Sans", display=["Shentox", "DejaVu Sans"],
                      title_italic=False)
    assert (p.display, p.text, p.title_italic) == (("Shentox", "DejaVu Sans"), ("DejaVu Sans",),
                                                   False)
    base = style.palette("skillcorner")
    assert replace(p, display=base.display, text=base.text, title_italic=base.title_italic) == base
    for bad in ((), [""], [3]):
        with pytest.raises(ValueError, match="one font family or several"):
            style.palette(display=bad)


def test_one_of_the_two_inks_reads_on_any_shirt():
    assert min(max(style.contrast(s, i) for i in style.INKS) for s in _random_hex(500)) > 3


def test_a_sequential_map_climbs_from_the_stage_to_its_colour():
    for mode in ("dark", "light"):
        p = style.palette(mode=mode)
        table = style.sequential(p["vision"], p)
        L = _lightness(table)
        assert style.to_hex(_linear(table[[0]]))[0] == p.stage
        assert style.to_hex(_linear(table[[-1]]))[0] == p["vision"]
        assert np.all(np.diff(L) > 0) if mode == "dark" else np.all(np.diff(L) < 0)


def _linear(table):
    return np.where(table <= 0.04045, table / 12.92, ((table + 0.055) / 1.055) ** 2.4)


def _lightness(table):
    """OKLab lightness of a (n, 3) sRGB table, unrounded."""
    return style.oklab_linear(_linear(table))[:, 0]


def test_a_diverging_map_has_two_arms_of_one_lightness_through_the_stage():
    """Sydney's sky blue against Adelaide's red: both ends at one lightness, the stage in the
    middle, and the lightness monotone along each arm."""
    p = style.palette()
    table = style.diverging("#6cace4", "#d71920", p)
    L = _lightness(table)
    assert L[0] == pytest.approx(L[-1], abs=0.01)
    assert L[127:129].min() == pytest.approx(style.oklab([p.stage])[0, 0], abs=0.01)
    assert np.all(np.diff(L[:128]) < 0) and np.all(np.diff(L[128:]) > 0)


def test_team_ends_keep_each_hue_at_one_lightness_and_pass_the_check():
    """Sydney's sky blue and Adelaide's yellow meet at one OKLCh lightness, each keeping its hue,
    both vivid enough to carry it, at 3:1 on the stage and apart for every reader."""
    for mode in ("dark", "light"):
        p = style.palette(mode=mode)
        ends = style.team_ends("#60afff", "#ffff00", p)
        got, asked = style.oklch(list(ends)), style.oklch(["#60afff", "#ffff00"])
        assert got[0, 0] == pytest.approx(got[1, 0], abs=0.01)
        assert np.abs(got[:, 2] - asked[:, 2]).max() < 3
        assert got[:, 1].min() >= style.CHROMA_FLOOR
        assert min(style.contrast(e, p.stage) for e in ends) >= 3
        assert min(style.delta_e(list(ends[:1]), list(ends[1:]), k)[0, 0]
                   for k in ("protan", "deutan")) >= style.CVD_TARGET


def test_a_diverging_map_falls_back_to_crameri_when_the_kits_would_mislead():
    """Two whites have no hue; two blues are too close; then the mode's Crameri map is drawn."""
    for mode in ("dark", "light"):
        p = style.palette(mode=mode)
        fallback = style.crameri(style.DIVERGING_FALLBACK[mode])
        for left, right in (("#ffffff", "#f2f2f2"), ("#1f4e9c", "#2257a8")):
            assert np.array_equal(style.diverging(left, right, p), fallback)


def test_crameris_maps_have_the_shape_they_are_chosen_for():
    """berlin is darkest in the middle and vik lightest, so each fallback's neutral sits near its
    mode's stage."""
    for mode, extreme in (("dark", np.argmin), ("light", np.argmax)):
        L = _lightness(style.crameri(style.DIVERGING_FALLBACK[mode]))
        assert abs(extreme(L) - 128) <= 8
    assert style.crameri("vik", 11).shape == (11, 3)


def test_the_fonts_ship_with_their_licences_and_register_once():
    """Nine files under the SIL Open Font License, which matplotlib finds by name once registered,
    without falling back to its default; a second call adds nothing (matplotlib lists a face under
    its family and under its typographic family, so one file can make two entries)."""
    from matplotlib import font_manager
    folder = files("trackviz") / "fonts"
    for licence in ("OFL-ChakraPetch.txt", "OFL-Inter.txt"):
        assert "SIL Open Font License, Version 1.1" in (folder / licence).read_text()
    assert all(Path(p).is_file() for p in style.font_paths())
    style.register_fonts()
    once = len(font_manager.fontManager.ttflist)
    style.register_fonts()
    assert len(font_manager.fontManager.ttflist) == once
    shipped = {f.name for f in font_manager.fontManager.ttflist if f.fname in style.font_paths()}
    assert {"Chakra Petch", "Inter"} <= shipped
    for family, weight in (("Chakra Petch", 700), ("Inter", 400)):
        found = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight),
                                      fallback_to_default=False)
        assert font_manager.get_font(found).family_name == family


def test_importing_style_leaves_matplotlib_alone():
    code = ("import sys, trackviz.style; "
            "print(any(m.split('.')[0] in ('matplotlib', 'cmcrameri') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_viewers_tokens_and_a_keepers_references_come_from_the_palette():
    p = style.palette()
    text = style.css(p)
    for role, colour in p.roles.items():
        assert f"--{role.replace('_', '-')}: {colour};" in text
    for k, v in style.GREYS.items():
        assert f"--g{k}: {v};" in text
    assert '--display: "Chakra Petch"' in text and f"--turf-dark: {p.turf_dark};" in text
    avoid = style.avoid(p)
    assert set(avoid.values()) == set(p.roles.values()) | {p.turf, p.turf_dark}


def test_the_report_reads_as_a_table():
    text = str(style.check(style.palette()))
    assert "focus" in text and "protan" in text and "on turf" in text
    assert "danger            turf" in text and "WARN danger" in text


def test_type_scale_names_a_family_each_and_sizes_against_the_body():
    assert style.TYPE["body"].scale == 1 and style.TYPE["title"].scale > style.TYPE["label"].scale
    assert {v.family for v in style.TYPE.values()} == {"display", "text"}
    assert all(itertools.chain.from_iterable(
        (p.display, p.text) for p in (style.palette(n) for n in style.PRESETS)))
