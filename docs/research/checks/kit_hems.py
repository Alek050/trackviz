"""Why `trackviz.kit.dress` cuts the mesh along the hems, and that the cut holds.

On MHR's own triangles (the bare avatar at rest), each hem's cloth ends at a ring of vertices that
zigzags across the plane its colour ends on: for every sleeve, shorts leg and glove's cuff and the
shirt at the waist, in `kit._hems`'s order, the cloth vertices with a bare neighbour and how far
each sits from the hem's plane, in centimetres. Then the same on the dressed avatar, where the
garment's edge is the cut's own vertices: how far they sit from the plane, and how many of the
rims' triangles fold back towards their garment, on a body that wears the gloves, since a cuff's
rim opens only there (tests/test_kit.py).

Needs the `avatars` extra. python docs/research/checks/kit_hems.py
"""
import numpy as np

from trackviz import avatar, kit

av = avatar.Avatar.build()
v, faces = av.vertices.cpu().numpy().astype(float), av.faces.cpu().numpy()
part = kit._segments(av)[av.index[:, 0].cpu().numpy()]
heads = kit._heads(av)
label, _, _ = kit._label(v, part, heads)
hems = kit._hems(av, part, heads)
names = [hem for s in "lr" for hem in (f"{s}_uparm", f"{s}_upleg", f"the {s} glove's cuff")]
names.append("the shirt at the waist")
assert len(names) == len(hems), "a label for every hem, in kit._hems's order"
edges = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
print("MHR's own mesh: the cloth's edge against its hem's plane, cm")
for (on, g, _, garment), name in zip(hems, names):
    cloth = on & (label == garment)
    other = on & (label != garment)
    crossing = edges[(cloth[edges[:, 0]] & other[edges[:, 1]])
                     | (cloth[edges[:, 1]] & other[edges[:, 0]])]
    ring = np.unique(np.where(cloth[crossing[:, 0]], crossing[:, 0], crossing[:, 1]))
    print(f"  {name}: {len(ring)} vertices, median {np.median(np.abs(g[ring])) * 100:.2f}, "
          f"max {np.abs(g[ring]).max() * 100:.2f}")

dressed = kit.dress(av)
n = len(v)
dv, df = dressed.vertices.cpu().numpy().astype(float), dressed.faces.cpu().numpy()
dv = dv + kit.gloves(dressed)[0]
pair = dressed.added[0].cpu().numpy()
on_dressed = kit._hems(dressed, kit._segments(dressed)[dressed.index[:, 0].cpu().numpy()], heads)
edge = np.arange(len(dv)) >= n
edge &= (np.arange(len(dv)) - n) % 4 == 0
rim = df[((df >= n) & np.isin((df - n) % 4, (1, 2))).all(1)]
normal = np.cross(dv[rim[:, 1]] - dv[rim[:, 0]], dv[rim[:, 2]] - dv[rim[:, 0]])
print("the dressed avatar: the garment's edge against its plane, cm, and the rims")
for (on, g, away, _), (bare, _, _, _), name in zip(on_dressed, hems, names):
    mine = bare[pair[rim[:, 0] - n, 0]]
    print(f"  {name}: edge max {np.abs(g[on & edge]).max() * 100:.4f}; rim triangles {mine.sum()}, "
          f"folded {(normal[mine] @ away <= 0).sum()}")
