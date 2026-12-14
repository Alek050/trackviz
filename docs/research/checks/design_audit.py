"""The 2D standard against the base of data-visualisation practice, measures M1 to M16 below.
Each carries its source and its threshold, fixed before the first run, and prints per preset and
mode, with a verdict where the source gives a number and the reference to compare with where it
does not.

The figures are the standard one of each output type and of each layer that brought a new mark, on
a real frame of 1996435, the frame the layers' tests read (28183; 28163 for the passing options,
the nearest that has some; 28184 for the vision, 790 for the pass lines, 28168 for the runs, 26350
for a run on its passing moment, 25192 for a possession, its phase and its last line, 612 for an
engagement third in its pressing chain, 4511 for the toy plugin's counter-press, 28162 for the
pressure per frame on the timeline and the formations, 48695 for a preset's options and its
marks over the half, 28168 for the options in view, over the vision muted, and 28163 again with
two defenders moved under the dangerous space, a moved frame), and each event map at 28183, the
move the goal's and the others over the whole match, in both modes and both presets, each drawn
by `canvas.figure` as any layer is. The toy plugin of tests/plugins/xregain carries the tiles and
the star. The colours of data in a figure (M15) and the tables' alignment (M16) are read off the
drawn artists; given a folder, each figure is saved there at full size and as a thumbnail a
quarter as wide, to be looked at near and far.

    python docs/research/checks/design_audit.py
    python docs/research/checks/design_audit.py --figures DIR
"""
import argparse
import colorsys
import itertools
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont
from matplotlib.image import AxesImage

from trackviz import kitcolours, layers, style, whatif
from trackviz.io.skillcorner import match_ids, read_match
from trackviz.scene import Scene
from trackviz.viz import Theme, canvas, furniture, marks, per_pair, players, surface
from trackviz.viz.pitch import CHALK, line_colour, points_per_metre

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "plugins" / "xregain"))
import trackviz_xregain  # noqa: E402

matplotlib.use("Agg")
MATCH = 1996435
VIEW_CM = 50.0                      # reading distance to a screen (Legge & Bigelow 2011)
CPS_DEG = 0.2                       # critical print size, x-height (Legge & Bigelow 2011)
TEXT, LARGE, GRAPHIC = 4.5, 3.0, 3.0   # WCAG 2.1, SC 1.4.3 and 1.4.11
MUTH_PX = 12                        # "everything below 12px will likely be too small" (Muth 2022)
# Szafir 2018, ND_x(p, s) = p / (c - k / s) on CIELAB's L, a and b: points (Eq. 5-7) by diameter,
# lines (Eq. 14-16) by thickness, in degrees, each model fitted on the sizes in FITTED
SZAFIR = {"point": ((0.0937, 0.0085), (0.0775, 0.0121), (0.0611, 0.0096)),
          "line": ((0.0742, 0.0023), (0.0623, 0.0015), (0.0425, 0.0009))}
FITTED, SZAFIR_P = {"point": (0.25, 2.0), "line": (0.05, 0.35)}, 0.5
# the line every mark renderer shares (a ring, a line, a comet's head), and a player's token
LINE_M, TOKEN_M = marks.LINE_M, players.TOKEN_M
SURFACE_ROLES = ("space", "dangerous_space", "vision")
# the shipped layers' lanes by role, and whether a table beside the pitch lists a lane's value
LANE_ROLES = {"options": True, "marking": True, "pressure": False}
REFERENCES = ("batlow", "berlin", "vik")
FIGURES = {"surface-two-teams": ("pitch_control", 28183, "Control of the space"),
           "surface-one-team": ("accessible_space", 28183, "Space it can reach"),
           "per-player": ("cover_shadow", 28183, "Dangerous space each defender covers"),
           "per-pair": ("passing_options", 28163, "By receiver"),
           "marks-line": ("offside", 28183, "Offside"),
           "marks-polygons": ("dominant_regions", 28183, "Dominant regions · Voronoi"),
           "paths": ("movement", 28183, "Movement"),
           "per-pair-marking": ("marking", 28183, "Marking"),
           "per-pair-pressing": ("pressing_intensity", 28183, "Pressing"),
           "surface-vision": ("vision", 28184, "Vision"),
           "marks-pass-lines": ("pass_lines", 790, "Line breaks"),
           "paths-runs": ("runs", 28168, "Runs"),
           "paths-runs-moment": ("runs", 26350, "Runs"),
           "per-player-possession": ("possession", 25192, "Pressure, options and EPV"),
           "per-pair-engagements": ("engagements", 612, "Engagements"),
           "marks-phase": ("phases", 25192, "Phase"),
           "marks-last-line": ("last_line", 25192, "Last line"),
           "tiles-star": ("xregain", 4511, "Toy xRegain"),
           "per-frame": ("arrival_pressure", 28162, "Pressure on the ball"),
           "marks-formations": ("formations", 28162, "Formations"),
           "preset-half": ("passing_options", 48695, "Diagonal inside the block"),
           "per-player-in-view": ("options_in_view", 28168, "In view"),
           "moved-frame": ("accessible_space", 28163, "Dangerous space"),
           "map-move": ("move_map", 28183, "Move"),
           "map-runs": ("run_map", 28183, "Off-ball runs"),
           "map-line-breaks": ("line_break_map", 28183, "Line-breaking passes"),
           "map-presses": ("press_map", 28183, "Presses"),
           "map-zones": ("zone_map", 28183, "Zones of control")}
# the keywords a figure's layer is drawn with, and the figure's own, where its new mark needs them
OPTIONS = {"paths-runs-moment": {"moment": True, "values": True},
           "preset-half": {"moment": True}, "moved-frame": {"dangerous": True}}
FIGURE_OPTIONS = {"preset-half": {"preset": "diagonal_inside_the_block"}}
# the players a figure's frame has moved, each to (x, y) in metres (`trackviz.whatif.move`)
MOVED = {"moved-frame": {51005: (-32.5, 3.5), 50949: (-31.0, 11.5)}}
# the layers drawn under a figure's own, muted, where its mark is read against them
UNDER = {"per-player-in-view": (("vision", {"ring": False}),)}
# a layer no package registers here, drawn as any is: the plugin test case of tests/plugins
OUTSIDE = {"xregain": trackviz_xregain.CounterPress}
THEMES = [(name, mode) for name in style.PRESETS for mode in ("dark", "light")]
# a two-sided field by meaning, and the same as tiles, enough for their colour tables
TWO_SIDED = layers.Surface(x=np.r_[0.0, 1.0], y=np.r_[0.0, 1.0], values=np.zeros((2, 2)),
                           diverging=True, style="danger|safe", ends=("Lower", "Higher"))
TILED = layers.Surface(x=np.r_[0.0, 1.0], y=np.r_[0.0, 1.0], values=np.zeros((2, 2)),
                       diverging=True, style="danger|safe", ends=("Lower", "Higher"),
                       size=np.ones((2, 2)))


# ── colour ──────────────────────────────────────────────────────────────────────────────────────

def lab_seen(color: str, cvd: str | None = None) -> np.ndarray:
    """CIELAB of a hex colour, as a reader with `cvd` sees it when given."""
    return style.lab(style.to_hex(style.simulate([color], cvd)) if cvd else [color])[0]


def composed(rgba: np.ndarray, under: str) -> np.ndarray:
    """(n, 3) sRGB of an (n, 4) RGBA table laid over `under`, as Agg composes it."""
    return rgba[:, 3:] * rgba[:, :3] + (1 - rgba[:, 3:]) * style.srgb([under])[0]


def steps(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CIEDE2000 between each two neighbours of a map, and its CIELAB (Crameri et al. 2020), on
    unrounded colours: at 8 bits two neighbours of a 256-step map can tie or swap by a level,
    noise a map's design does not make."""
    lab = style.lab_rgb(rgb)
    return style.ciede2000(lab[:-1], lab[1:]), lab


def variation(d: np.ndarray) -> float:
    """The coefficient of variation of a map's steps: 0 when every step looks the same."""
    return float(d.std() / d.mean())


def ovi(lab: np.ndarray, under: np.ndarray, end: np.ndarray) -> float:
    """Schloss et al. (2019)'s Opacity Variation Index: log(1 + the RMS distance in CIELAB from each
    colour to the line from the background to the map's end), near 0 for a map that reads as an
    opacity."""
    seg = end - under
    t = np.clip((lab - under) @ seg / (seg @ seg), 0, 1)
    return float(np.log(np.sqrt((np.linalg.norm(lab - under - t[:, None] * seg, axis=1) ** 2)
                                .mean()) + 1))


def degrees(pt: float) -> float:
    """The visual angle of `pt` points at the figure's nominal size from VIEW_CM."""
    return float(np.degrees(2 * np.arctan(pt * 2.54 / 72 / 2 / VIEW_CM)))


def szafir(a: str, b: str, size: float, kind: str, cvd: str | None = None) -> tuple[float, bool]:
    """Szafir (2018)'s ΔE_p,s (Eq. 4) between two colours on marks `size` degrees across, 1 where a
    p share of readers see it; and whether `size` lies inside the sizes the model was fitted on,
    outside which the nearest fitted size is used."""
    lo, hi = FITTED[kind]
    s = min(max(size, lo), hi)
    nd = np.array([SZAFIR_P / (c - k / s) for c, k in SZAFIR[kind]])
    d = (lab_seen(a, cvd) - lab_seen(b, cvd)) / nd
    return float(np.sqrt((d ** 2).sum())), lo <= size <= hi


def arms(rgb: np.ndarray) -> str:
    """A two-sided map as drawn, (257, 3) sRGB with its middle on row 128: each arm's steps' CV
    (M1), the arms' worst asymmetry from the middle (M6), and its two ends apart for a protan and
    a deutan reader, OKLab ΔE × 100 against the check's target (`style.check`)."""
    d, lab = steps(rgb)
    cv = max(variation(d[:128]), variation(d[128:]))
    left, right = style.ciede2000(lab[128], lab[127::-1]), style.ciede2000(lab[128], lab[129:])
    asym = float(np.max(np.abs(left - right)) / max(left.max(), right.max()))
    apart = min(style.delta_e_rgb(rgb[:1], rgb[-1:], k)[0, 0] for k in ("protan", "deutan"))
    return (f"arms' CV {cv:.2f}, worst asymmetry {asym:.0%}, ends {apart:.1f} apart for a "
            f"colour-blind reader [{'meets' if apart >= style.CVD_TARGET else 'misses'} the "
            f"check's {style.CVD_TARGET:g}]")


def surface_field(role: str | None) -> layers.Surface:
    """A two-cell field, enough for the renderer's colour table: one-team in `role`, or two-team in
    the kits when None."""
    v = np.zeros((2, 2))
    if role is None:
        return layers.Surface(x=np.r_[0.0, 1.0], y=np.r_[0.0, 1.0], values=v, diverging=True,
                              teams=("home", "away"), style="kit")
    return layers.Surface(x=np.r_[0.0, 1.0], y=np.r_[0.0, 1.0], values=v, style=role)


# ── the measures ────────────────────────────────────────────────────────────────────────────────

def ramps(t: Theme, sheets: list[dict]) -> list[str]:
    """M1 to M6: every surface's map as drawn on each surface it can sit on. M4 asks more to be
    lighter on a surface darker than mid-grey, CIELAB L* under 50, and darker on a lighter one:
    the dark stage and the turf, which a figure of either mode can sit on, against the light
    stage."""
    p, out = t.palette, []
    worst_ref = max(variation(steps(style.crameri(r, 257))[0]) for r in REFERENCES)
    for on, under in p.surfaces.items():
        if on == "panel":
            continue
        u = style.lab_rgb(style.srgb([under]))[0]
        for role in SURFACE_ROLES:
            rgba = surface.table(surface_field(role), theme=t, surface=on, n=257)
            d, lab = steps(composed(rgba, under))
            rising = np.diff(lab[:, 0])
            monotone = bool((rising > -1e-9).all() or (rising < 1e-9).all())
            lighter = lab[-1, 0] > lab[0, 0]
            right_way = lighter if u[0] < 50 else not lighter
            cv = variation(d)
            out.append(
                f"M1-M5 {role:15s} on {on:9s} CV {cv:.2f} "
                f"[{'meets' if cv <= worst_ref else 'misses'} Crameri's worst {worst_ref:.2f}]; "
                f"first fifth {d[:51].sum() / d.sum():.0%} of the ΔE; "
                f"L* {'monotone' if monotone else 'NOT monotone'} [M2], "
                f"range {np.ptp(lab[:, 0]):.0f} [M3, Datawrapper's mean 69]; "
                f"more is {'lighter' if lighter else 'darker'} "
                f"[M4 {'meets' if right_way else 'misses'}]; OVI {ovi(lab, u, lab[-1]):.2f} [M5]")
        cvs, asym, fallback = [], [], 0
        for sheet in sheets:
            kits = kitcolours.match_kits(sheet, style.avoid(p))
            fallback += style.team_ends(kits["home"].shirt, kits["away"].shirt, p) is None
            rgba = surface.table(surface_field(None), kits, t, on, n=257)
            d, lab = steps(composed(rgba, under))
            cvs.append(variation(d))
            left = style.ciede2000(lab[128], lab[127::-1])
            right = style.ciede2000(lab[128], lab[129:])
            asym.append(float(np.max(np.abs(left - right)) / max(left.max(), right.max())))
        centre = style.lab_rgb(style.srgb([under]))[0]
        out.append(
            f"M1/M6 two-team on {on:9s} over {len(sheets)} matches: CV median "
            f"{np.median(cvs):.2f}, worst {max(cvs):.2f}; arms' worst asymmetry {max(asym):.0%}; "
            f"Crameri's map in "
            f"{fallback}; centre L* {centre[0]:.0f}, chroma {np.hypot(*centre[1:]):.0f} "
            f"[Muth 2018: light grey, not white]")
        two = surface.table(TWO_SIDED, theme=t, surface=on, n=257)
        out.append(f"M1/M6 two-sided danger|safe on {on:9s}: {arms(composed(two, under))}")
    base = surface.base(t)
    out.append(f"M1/M6 tiles danger|safe over their base {base}: "
               f"{arms(surface.tile_colours(TILED, theme=t, n=257))}; the base on the stage "
               f"{style.contrast(base, p.stage):.2f}:1 [M9's 3:1]")
    refs = ", ".join(f"{r} {variation(steps(style.crameri(r, 257))[0]):.2f}" for r in REFERENCES)
    vir = [matplotlib.colormaps[m](np.linspace(0, 1, 257))[:, :3] for m in ("viridis", "cividis")]
    out.append(f"M1 references, CV: {refs}, viridis {variation(steps(vir[0])[0]):.2f}, "
               f"cividis {variation(steps(vir[1])[0]):.2f}")
    return out


def meanings_apart(t: Theme, per_m: float) -> list[str]:
    """M7: every two meanings on a line LINE_M wide, normal and colour-blind."""
    p, size = t.palette, degrees(LINE_M * per_m)
    rows = []
    for a, b in itertools.combinations(style.MEANINGS, 2):
        seen = {v: szafir(p.meanings[a], p.meanings[b], size, "line", None if v == "normal"
                          else v) for v in ("normal", "protan", "deutan")}
        low = [f"{v} {d:.2f}" for v, (d, _) in seen.items() if d < 1]
        if low:
            rows.append(f"{a}/{b} " + ", ".join(low))
    fit = szafir("#000000", "#ffffff", size, "line")[1]
    edge = degrees(per_pair.EDGE_PT)
    lane = {v: szafir(p["safe"], p["danger"], edge, "line", v)[0] for v in ("protan", "deutan")}
    return [f"M7 lines {LINE_M} m = {size:.3f} deg{'' if fit else ' (outside the fitted sizes)'}"
            f": pairs under 1 JND: {'; '.join(rows) or 'none'}",
            f"M7 a lane's edges, {per_pair.EDGE_PT} pt = {edge:.4f} deg (under the fitted 0.05, so "
            f"at most): safe/danger protan {lane['protan']:.2f}, deutan {lane['deutan']:.2f} JND, "
            f"each edge named in the legend and, asked, by its receiver (`tags=`)"]


def texts(t: Theme) -> list[str]:
    """M8: each kind of text on what it is drawn on: a tag's in the ink `furniture.tag` picks, a
    name or the ball's height in its ink on its halo (`players.word`), which WCAG counts as its
    background."""
    p, m = t.palette, style.muted(t.palette)
    best = {c: max(furniture.TAG_INKS, key=lambda i, c=c: style.contrast(c, i)) for c in
            list(p.meanings.values()) + list(m.meanings.values())}
    kinds = [("title", p.ink, p.stage, "title"), ("chip", p.ink, p.chip, "chip"),
             ("caption and credit", p.mute, p.stage, "caption"),
             ("legend heading", p.ink, p.stage, "label"), ("legend words", p.ink, p.stage, "body"),
             ("table header", p.mute, p.stage, "caption"), ("table cell", p.ink, p.stage, "body")]
    kinds += [(f"tag on {k}", best[c], c, "label") for k, c in p.meanings.items()]
    kinds += [(f"tag on muted {k}", best[c], c, "label") for k, c in m.meanings.items()]
    kinds += [(f"name and ball height, haloed on {s}", *players.word(p, s), "caption")
              for s in p.surfaces if s != "panel"]
    rows = []
    for name, fg, bg, kind in kinds:
        f = t.font(kind)
        floor = LARGE if f["size"] >= 18 or (f["size"] >= 14 and f["weight"] >= 700) else TEXT
        c = style.contrast(fg, bg)
        if c < floor:
            rows.append(f"{name} {c:.2f}:1 under {floor:g}")
    return [f"M8 texts under WCAG 1.4.3: {'; '.join(rows) or 'none'}"]


def graphics(t: Theme) -> list[str]:
    """M9: the marks a reader needs, on what they sit on, alone or cased."""
    p, rows = t.palette, []
    for (role, on), (c, ink) in style.check(p).marks.items():
        if c < GRAPHIC and not ink:
            rows.append(f"{role} on {on} {c:.2f}:1 uncased")
    over = {s: bg for s, bg in p.surfaces.items() if s != "panel"}
    for s, bg in over.items():
        for role, listed in LANE_ROLES.items():
            ends = [style.contrast(style.over(p[role], a, bg), bg)
                    for a in (per_pair.ALPHA[0], sum(per_pair.ALPHA))]
            case = t.case(style.over(p[role], sum(per_pair.ALPHA), bg), bg)
            rows.append(f"{role} lane on {s} {ends[0]:.3f}:1 at its floor, {ends[1]:.3f}:1 at "
                        f"full strength, {f'cased in {case}' if case else 'uncased'} "
                        f"({'its values in the table' if listed else 'no table'})")
        fill = style.over(p["safe"], marks.FILL_ALPHA, bg)
        rows.append(f"a polygon's fill on {s} {style.contrast(fill, bg):.2f}:1 (its edge full)")
    rows.append(f"pitch lines on stage {style.contrast(line_colour(p), p.stage):.2f}:1")
    if p.mode == "dark":
        chalk = min(style.contrast(CHALK, g) for g in (p.turf, p.turf_dark))
        rows.append(f"chalk on turf {chalk:.2f}:1")
    return [f"M9 graphics, WCAG 1.4.11: {'; '.join(rows)}"]


def kit_pairs(t: Theme, sheets: list[dict], per_m: float) -> list[str]:
    """M10: every sheet's kits on the pitch, against each other and against the offside red."""
    p, token = t.palette, degrees(TOKEN_M * per_m)
    cased, close, red, jnd = 0, [], [], []
    for sheet in sheets:
        kits = kitcolours.match_kits(sheet, style.avoid(p))
        home, away = kits["home"].shirt, kits["away"].shirt
        cased += sum(style.contrast(s, p.stage) < GRAPHIC for s in (home, away))
        worst = min(style.delta_e([home], [away], k)[0, 0] for k in ("protan", "deutan"))
        if worst < style.CVD_TARGET:
            close.append(f"{sheet['home_team']['short_name']} v {sheet['away_team']['short_name']}"
                         f" {worst:.1f}")
        for side, s in (("home", home), ("away", away)):
            d = min(style.delta_e([s], [p["offside_position"]], k)[0, 0]
                    for k in ("protan", "deutan"))
            if d < style.CVD_TARGET:
                red.append(f"{sheet[f'{side}_team']['short_name']} {s} {d:.1f}")
        jnd.append(min(szafir(home, away, token, "point", k)[0] for k in ("protan", "deutan")))
    return [f"M10 {2 * len(sheets)} kits: {cased} under 3:1 on the stage (cased); home and away "
            f"under {style.CVD_TARGET:g} for a colour-blind reader in {len(close)}: "
            f"{'; '.join(close) or 'none'}; shirts under {style.CVD_TARGET:g} from the offside "
            f"red: {'; '.join(sorted(set(red))) or 'none'}; tokens {token:.2f} deg, home/away "
            f"worst {min(jnd):.2f} JND (Szafir)"]


def background(t: Theme) -> list[str]:
    """M11: the stage and the panel against Muth's ranges; the turf's lightness and chroma."""
    p, rows = t.palette, []
    for name in ("stage", "panel"):
        h, s, v = colorsys.rgb_to_hsv(*style.srgb([getattr(p, name)])[0])
        ok = (s <= 0.20 and 0.10 <= v <= 0.25) if p.mode == "dark" else (v >= 0.95 and s <= 0.07)
        rows.append(f"{name} HSV S {s:.0%} V {v:.0%} [{'meets' if ok else 'misses'}]")
    turf = style.lab([p.turf])[0]
    rows.append(f"turf L* {turf[0]:.0f} chroma {np.hypot(*turf[1:]):.0f}")
    return [f"M11 {'; '.join(rows)}"]


def font_files() -> dict[tuple[str, int], TTFont]:
    """The shipped faces by family role and weight."""
    faces = {("display", 600): "ChakraPetch-SemiBold", ("display", 700): "ChakraPetch-Bold",
             ("text", 400): "Inter-Regular", ("text", 500): "Inter-Medium",
             ("text", 600): "Inter-SemiBold"}
    by_name = {Path(f).stem: f for f in style.font_paths()}
    return {k: TTFont(by_name[v]) for k, v in faces.items()}


def type_scale(t: Theme, per_m: float) -> list[str]:
    """M12 to M14: the sizes of every kind of text, how large they look, and the figures' widths."""
    fonts, rows, sizes = font_files(), [], []
    em = players.NUMBER_SHARE * TOKEN_M * per_m
    kinds = [(k, s.family, s.weight, t.size * s.scale, s.caps) for k, s in style.TYPE.items()]
    kinds += [("tag", "display", 600, em, False), ("shirt number", "display", 600, em, True)]
    for name, family, weight, size, caps in kinds:
        f = fonts[(family, weight)]
        height = (f["OS/2"].sCapHeight if caps else f["OS/2"].sxHeight) / f["head"].unitsPerEm
        deg = degrees(size * height)
        sizes.append(size)
        rows.append(f"{name} {size:.2f} pt = {size * 96 / 72:.1f} px, {'cap' if caps else 'x'}-"
                    f"height {deg:.3f} deg [{'meets' if deg >= CPS_DEG else 'under'} {CPS_DEG}"
                    f"{'' if deg >= CPS_DEG else f', needs the figure {CPS_DEG / deg:.2f}x'}]"
                    f"{'' if size * 96 / 72 > MUTH_PX else ' [under 12 px]'}")
    levels = sorted(set(np.round(sizes, 2)))
    ratios = ", ".join(f"{b / a:.2f}" for a, b in itertools.pairwise(levels))
    inter = fonts[("text", 400)]
    cmap = inter.getBestCmap()
    widths = {inter["hmtx"][cmap[ord(d)]][0] for d in "0123456789"}
    gsub = {r.FeatureTag for r in inter["GSUB"].table.FeatureList.FeatureRecord}
    return [f"M12 {r}" for r in rows] + [
        f"M13 {len(levels)} sizes {', '.join(f'{x:g}' for x in levels)} pt, each over the last: "
        f"{ratios}",
        f"M14 Inter's digits: {len(widths)} advance width{'s' if len(widths) > 1 else ''}, "
        f"{'tabular' if len(widths) == 1 else 'proportional'} by default; tnum "
        f"{'offered' if 'tnum' in gsub else 'absent'}"]


# ── the figures ─────────────────────────────────────────────────────────────────────────────────

def figure(scene: Scene, name: str, t: Theme) -> canvas.Canvas:
    """The standard figure of one output type or layer, drawn by `canvas.figure` with its legend
    and its size as it picks them, on its frame as tracked or with the players MOVED moves."""
    layer, frame, what = FIGURES[name]
    lay = OUTSIDE[layer]() if layer in OUTSIDE else layers.get(layer, **OPTIONS.get(name, {}))
    under = [layers.get(n, **o) for n, o in UNDER.get(name, ())]
    at = whatif.move(scene.at(frame), MOVED[name]) if name in MOVED else frame
    return canvas.figure(scene, at, [lay, *under], what={layer: what}, theme=t,
                         **FIGURE_OPTIONS.get(name, {}))


def data_colours(c: canvas.Canvas) -> list[str]:
    """M15: the distinct colours of data on the pitch and on the timeline's strip under it, the
    pitch's own, the stage and the inks left out, two colours under 3 apart in OKLab × 100 taken
    as one."""
    from matplotlib.collections import Collection
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, PathPatch
    p = c.theme.palette
    skip = {p.stage, p.panel, p.turf, p.turf_dark, line_colour(p), CHALK, *style.INKS, p.rule,
            p.ink, p.mute}
    found = []
    fw, fh = c.fig.get_size_inches()
    strips = [a for a in c.fig.axes if c.strip and np.allclose(
        a.get_position().bounds, (c.strip[0] / fw, c.strip[1] / fh, c.strip[2] / fw,
                                  c.strip[3] / fh))]
    for a in [x for ax in (c.ax, *strips) for x in ax.get_children()]:
        if isinstance(a, PathPatch):                 # text set as paths: numbers and tags
            continue
        if isinstance(a, Patch):
            found += [to_hex(a.get_facecolor()) if a.get_fill() and a.get_facecolor()[3] else None,
                      to_hex(a.get_edgecolor()) if a.get_linewidth() and a.get_edgecolor()[3]
                      else None]
        elif isinstance(a, Line2D):
            found.append(to_hex(a.get_color()))
        elif isinstance(a, Collection):
            found += [to_hex(f) for f in a.get_facecolors()]
        elif isinstance(a, AxesImage) and np.ndim(a.get_array()) == 3:   # RGBA: its own colours
            arr = np.asarray(a.get_array(), float)
            seen = np.unique(np.round(arr[..., :3][arr[..., 3] > 0] * 255), axis=0)
            found += ["#" + "".join(f"{int(v):02x}" for v in row) for row in seen]
        elif isinstance(a, AxesImage):
            found += [to_hex(a.get_cmap()(0.0)), to_hex(a.get_cmap()(1.0))]
    kept = []
    for h in found:
        if h is None or h.lower() in {s.lower() for s in skip}:
            continue
        if all(style.delta_e([h], [k])[0, 0] >= 3 for k in kept):
            kept.append(h)
    return kept


def ink_edges(c: canvas.Canvas) -> list[float]:
    """Each table cell's drawn ink's right edge in points, read off the patch whose path is the
    cell's text (`furniture.tabular`), matched in the order the table drew them."""
    patches, used, edges = c.legend.ax.patches, set(), []
    for cell in c.legend.cells:
        kw = c.theme.font("body") | ({"weight": furniture.TABLE_BOLD} if cell.bold else {})
        want = furniture.tabular(cell.text, kw)[0].vertices
        k = next(i for i, p in enumerate(patches) if i not in used
                 and p.get_path().vertices.shape == want.shape
                 and np.allclose(p.get_path().vertices, want))
        used.add(k)
        x1 = patches[k].get_path().get_extents(patches[k].get_transform()).x1
        edges.append(x1 * 72 / c.fig.dpi)
    return edges


def table_rules(c: canvas.Canvas) -> str:
    """M16: how far apart each column's cells' drawn ink ends, whether they carry as many
    decimals, their figures tabular, and whether a line runs between the rows (`Legend.cells`,
    what the table drew, and the patches it drew them as)."""
    if not c.legend.cells:
        return "no table"
    columns: dict[float, list[str]] = {}
    ends: dict[float, list[float]] = {}
    for cell, edge in zip(c.legend.cells, ink_edges(c)):
        columns.setdefault(round(cell.right, 3), []).append(cell.text)
        ends.setdefault(round(cell.right, 3), []).append(edge)
    spread, pixel = max(max(e) - min(e) for e in ends.values()), 72 / c.theme.dpi
    decimals = [len({len(s.split(".")[1].rstrip("%")) if "." in s else 0 for s in col}) == 1
                for col in columns.values()]
    kw = c.theme.font("body")
    tabular = furniture.tabular("1111", kw)[1] == furniture.tabular("0000", kw)[1]
    rows = [cell.baseline for cell in c.legend.cells]
    low, high = min(rows) - kw["size"], max(rows) + 2 * kw["size"]   # the header's row included
    lines = sum(low <= line.get_ydata().min() and line.get_ydata().max() <= high
                for line in c.legend.ax.lines)
    return (f"{len(columns)} columns, each one's ink ending within {spread:.3f} pt "
            f"[{'meets' if spread < pixel / 2 else 'misses'} half a pixel at {c.theme.dpi} dpi]; "
            f"decimals one per column "
            f"{'in all' if all(decimals) else 'NOT in all'}; figures "
            f"{'tabular' if tabular else 'proportional'}; {lines} lines among the rows")


def figures(out: Path | None) -> list[str]:
    """Every standard figure in every theme, its M15 and M16, saved to `out` when given."""
    import PIL.Image
    scene, rows = Scene.load(MATCH), []
    for (name, mode), fig in itertools.product(THEMES, FIGURES):
        t = Theme.preset(name, mode)
        c = figure(scene, fig, t)
        c.fig.canvas.draw()
        colours = data_colours(c)
        row = f"M15 {fig:17s} {name:11s} {mode:5s} {len(colours)} data colours {colours}"
        if c.legend is not None and c.legend.flow == "down":
            row += f" | M16 {table_rules(c)}"
        rows.append(row)
        if out:
            path = c.save(out / f"{fig}-{name}-{mode}.png")
            img = PIL.Image.open(path)
            img.resize((img.width // 4, img.height // 4), PIL.Image.LANCZOS).save(
                out / f"{fig}-{name}-{mode}-far.png")
        plt.close(c.fig)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures", type=Path, help="a folder for the standard figures")
    args = ap.parse_args()
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
    sheets = [read_match(m).sheet for m in match_ids()]
    scene = Scene.load(MATCH)
    lay = layers.get("pitch_control")
    probe = canvas.scene_canvas(scene, 28183, lay.title(scene.at(28183)), theme=Theme(),
                                layers=(lay,))
    per_m = points_per_metre(probe.ax)
    plt.close(probe.fig)
    print(f"scale: {per_m:.3f} pt per metre on the standard canvas of {MATCH} with its layer's "
          f"title and credit, seen at its nominal size from {VIEW_CM:g} cm")
    for name, mode in THEMES:
        t = Theme.preset(name, mode)
        print(f"\n{name} {mode}")
        for line in (ramps(t, sheets) + meanings_apart(t, per_m) + texts(t) + graphics(t)
                     + kit_pairs(t, sheets, per_m) + background(t)):
            print(line)
    print()
    for line in type_scale(Theme(), per_m):
        print(line)
    print()
    for line in figures(args.figures):
        print(line)


if __name__ == "__main__":
    main()
