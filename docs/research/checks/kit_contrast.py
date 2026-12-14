"""Which kits carry a number that reads poorly on its shirt, on every match sheet in `data/`.

`trackviz.kitcolours` takes the sheet's colours as given, the trims in the number's, so a number
with little contrast is the kit's own and stays. Contrast is WCAG 2.x's ratio of relative luminance,
from 1 to 21 (`trackviz.style.contrast`), and a kit is flagged under 3:1, WCAG's floor for large
text and graphics.

python docs/research/checks/kit_contrast.py
"""
from trackviz import kitcolours, style
from trackviz.io.skillcorner import match_ids, read_match

FLOOR = 3.0

kits = 0
for match_id in match_ids():
    sheet = read_match(match_id).sheet
    for side in ("home", "away"):
        k = kitcolours.Kit.from_sheet(sheet[f"{side}_team_kit"])
        kits += 1
        if style.contrast(k.shirt, k.number) < FLOOR:
            print(f"{match_id} {side}, {sheet[f'{side}_team']['short_name']}, "
                  f"{sheet[f'{side}_team_kit']['name']}: number {k.number} on shirt {k.shirt}, "
                  f"{style.contrast(k.shirt, k.number):.2f}:1")
print(f"{kits} kits on {len(match_ids())} match sheets")
