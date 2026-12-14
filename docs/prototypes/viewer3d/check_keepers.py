"""The goalkeepers' colours in every match: what each keeper stands closest to and how far, in
CIEDE2000, and a figure of every match.

`kitcolours.keepers` takes the pair of candidate shirts that keeps the closest of the teams' shirts,
shorts and socks, the colours the page paints over the pitch (`trackviz.style.avoid` of the page's
palette) and the other keeper furthest away. This prints that closest thing for each keeper and,
given a path, draws per match the two teams' shirts and then the keepers':

    python docs/prototypes/viewer3d/check_keepers.py keepers.png
"""
import sys

import matplotlib
import matplotlib.pyplot as plt

from trackviz import kitcolours, style
from trackviz.io.skillcorner import match_ids, read_match
from trackviz.viewer import PALETTE

matplotlib.use("Agg")
STAGE, INK = PALETTE.stage, PALETTE.ink
SIDES = ("home", "away")


def closest(shirt: str, seen: dict[str, str]) -> tuple[str, float]:
    """The colour of `seen` nearest `shirt`, by name, and how far in CIEDE2000."""
    d = style.ciede2000(style.lab([shirt])[0], style.lab(list(seen.values())))
    return list(seen)[int(d.argmin())], float(d.min())


def draw(rows: list[tuple], avoid: dict[str, str], path: str) -> None:
    """Per match, one line: the home and away shirts, then the home and away keepers, each keeper
    with its closest thing and the distance; above, the colours the keepers stand apart from."""
    by_match: dict[int, dict] = {}
    for row in rows:
        by_match.setdefault(row[0], {})[row[1]] = row
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(by_match) + 2.2), facecolor=STAGE)
    ax.set_facecolor(STAGE)
    for i, (use, color) in enumerate(avoid.items()):
        ax.add_patch(plt.Rectangle((i * 1.1, -2.2), 1, 0.9, color=color))
        ax.text(i * 1.1 + 0.5, -2.35, use, color=INK, fontsize=6, rotation=40, ha="left")
    for y, (match_id, sides) in enumerate(by_match.items()):
        ax.text(-0.2, y + 0.45, f"{match_id}", color=INK, fontsize=7, ha="right", va="center")
        for x, side in zip((0, 1.1, 3.0, 6.6), SIDES * 2):
            _, _, team, shirt, keeper, use, d = sides[side]
            shown = shirt if x < 3 else keeper
            ax.add_patch(plt.Rectangle((x, y), 1, 0.9, color=shown))
            if x >= 3:
                ax.text(x + 1.05, y + 0.45, f"{d:.0f} {use}", color=INK, fontsize=6, va="center")
            else:
                ax.text(x + 0.5, y + 0.45, team.split()[0][:7], color=INK, fontsize=5, ha="center",
                        va="center", bbox={"facecolor": STAGE, "alpha": 0.55, "pad": 0.6,
                                           "linewidth": 0})
    ax.set_xlim(-1.4, 10.4)
    ax.set_ylim(len(by_match) + 0.2, -3.6)
    ax.axis("off")
    fig.savefig(path, dpi=160, facecolor=STAGE)


avoid = style.avoid(PALETTE)
rows = []
for match_id in match_ids():
    sheet = read_match(match_id).sheet
    teams = {side: kitcolours.Kit.from_sheet(sheet[f"{side}_team_kit"]) for side in SIDES}
    keepers = kitcolours.keepers(teams["home"], teams["away"], avoid)
    seen = kitcolours.references(teams["home"], teams["away"], avoid)
    for side, other in zip(SIDES, SIDES[::-1]):
        use, d = closest(keepers[side].shirt, seen | {"the other keeper": keepers[other].shirt})
        rows.append((match_id, side, sheet[f"{side}_team"]["short_name"], teams[side].shirt,
                     keepers[side].shirt, use, d))
        print(f"{match_id} {side:4s} {rows[-1][2]:18s} shirt {teams[side].shirt:8s} keeper "
              f"{keepers[side].shirt} closest {use}, {d:.1f}")
worst = min(rows, key=lambda r: r[-1])
print(f"{len(rows)} keepers in {len(match_ids())} matches; the closest call: {worst[0]} "
      f"{worst[1]}, {worst[5]} at {worst[6]:.1f}; {len(kitcolours.PALETTE)} candidate shirts")
if len(sys.argv) > 1:
    draw(rows, avoid, sys.argv[1])
