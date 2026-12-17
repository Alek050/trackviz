"""The page's ports of the package's layers: for each layer worked out again on a frame with
players moved (`Layer.recomputes`) that the page does not draw its own way, a JavaScript function
of the frame as `trackviz.viewer.moved.inputs` gives it, returning the numbers the layer's outputs
hold on that frame, so the page packs them as `trackviz.viewer.layers.export` packs the layer's own
and draws them with the same renderers.

A port is `<layer>.js` here, which sets `PORTS.<layer> = (frame, given) => outputs`, `given` being
what `static` hands it once per match; `common.js`, loaded first, holds what every port may read,
and a file whose name starts with "_", loaded next, what a few share, a library's core say. A
layer's `<layer>.py` here, where it has one, gives `static(layer, match) -> dict`, the numbers the
layer fixes or fits, read from the package so none is typed twice; `inputs(ctx, order) -> dict`,
the per-frame inputs no other layer reads (`moved.inputs`, "extra"), read off the real frame, so
none may depend on where a player stands; and `TOLERANCE`, how far its port may sit from the layer
in docs/prototypes/viewer3d/check_ports.py, by quantity ("value", "strength", "xy"), with the reason
for each.

What a port returns, one entry per output in the layer's order, each player by his slot:

    Surface    {type, heading, style, x, y, vmax, values, size, shade}, each grid (ny * nx)
               row-major with NaN where a cell has none, size and shade null where the layer has
               none, x and y ascending
    PerPlayer  {type, heading, style, vmax, values: [[slot, value], ...]}
    PerPair    {type, heading, style, pairs: [[from, to, value, strength, edge], ...]}
    Marks      {type, heading, style, marks: [[kind, [[x, y], ...], text, team, glyph], ...]}
    PerFrame   {type, heading, style, value, vmax}
"""
from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...io import Match
    from ...layers import Context, Layer

HERE = Path(__file__).parent
PORTED = tuple(sorted(p.stem for p in HERE.glob("*.js")
                     if p.stem != "common" and not p.stem.startswith("_")))


def files(names: Sequence[str] = PORTED) -> list[Path]:
    """The scripts the page inlines for the ports `names`: `common.js`, the shared ones, then
    each port."""
    return [HERE / "common.js", *sorted(HERE.glob("_*.js")), *(HERE / f"{n}.js" for n in names)]


def _module(name: str) -> ModuleType | None:
    return import_module(f"{__name__}.{name}") if (HERE / f"{name}.py").exists() else None


def static(layer: Layer, match: Match) -> dict:
    """What the port of `layer` reads once per match: its `<layer>.py`'s `static`, else nothing."""
    m = _module(layer.name)
    return m.static(layer, match) if m is not None and hasattr(m, "static") else {}


def inputs(ctx: Context, order: Sequence[int]) -> dict:
    """Each port's own per-frame inputs on `ctx`, by layer name, the players in `order`."""
    found = {}
    for name in PORTED:
        m = _module(name)
        if m is not None and hasattr(m, "inputs"):
            found[name] = m.inputs(ctx, order)
    return found


def tolerance(name: str) -> dict[str, float]:
    """How far the port of layer `name` may sit from the layer, by quantity."""
    m = _module(name)
    return dict(getattr(m, "TOLERANCE", {})) if m is not None else {}
