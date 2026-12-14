"""The layer interface and its registry: how any model, the package's or anyone's, becomes a visual
without a change to the renderers.

A layer is a function of one frame. It declares where its numbers come from (citation, licence,
verdict and provenance) and whether it is offered on a frame where a player has been moved, and it
returns one of six output types. Renderers know only the six types, so a new model draws by what
it returns, never by what it is.

Layers shipped here register with `@register` in the modules SHIPPED names; another package
declares its own under the entry point group `trackviz.layers` in its pyproject.toml, and
`available()` finds both. A renderer calls `run` (`trackviz.viz.canvas.figure` does): it drops a
layer that does not recompute from a moved frame and tags everything computed on a moved frame as
moved, so a moved frame never passes for a real one. Each output checks its geometry when it is
built, so a plugin's mistake fails in the plugin, not in a renderer.

A layer's citation, licence and verdict with the tests that pin its numbers are its validation
card, which a layer shipped here must carry and a plugin may:

    python -m trackviz.layers           every registered layer's card
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib import import_module
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, ClassVar, Literal, get_args

import numpy as np
import pandas as pd

from .io import Match

if TYPE_CHECKING:
    from .scene import Scene

ENTRY_POINT_GROUP = "trackviz.layers"
# the package's own layers, imported by `available()` so their `@register` runs
SHIPPED = ("trackviz.movement", "trackviz.pitch_control", "trackviz.dominant_regions",
           "trackviz.offside", "trackviz.block", "trackviz.passing_options",
           "trackviz.accessible_space", "trackviz.obso", "trackviz.marking", "trackviz.pressing",
           "trackviz.player_view", "trackviz.runs", "trackviz.possession",
           "trackviz.engagements", "trackviz.phases", "trackviz.formations",
           "trackviz.pressure", "trackviz.maps")
Verdict = Literal["WRAP", "IMPLEMENT", "PROVIDER"]
Provenance = Literal["measured", "provider model", "derived", "estimated", "moved"]
# What a layer or one of its outputs may declare: "moved" is set by `run` alone, or a real frame
# would read as a moved one.
_DECLARABLE = tuple(p for p in get_args(Provenance) if p != "moved")


@dataclass(frozen=True, eq=False)
class Context:
    """What a layer sees at one frame, in the canonical tables' names (`trackviz.io`).

    frame    the frames-table row of this frame
    players  the players-table rows of this frame, with vx, vy and vel when they come from the cache
    events   the dynamic events active at this frame, placed on the tracking; empty when none
    moved    ids of the players moved on this frame; empty on a real frame
    scene    the match the frame belongs to (`trackviz.scene.Scene`), for a layer that reads other
             frames, a trail or what happens next; None for a frame built by hand
    """

    match: Match
    frame: pd.Series
    players: pd.DataFrame
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    moved: frozenset[int] = frozenset()
    scene: Scene | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class Output:
    """What every output carries besides its geometry: a style token the theme maps to colours and
    line styles; the provenance, which `run` fills in from the layer when it is left None; the
    heading the legend sets over its keys, the figure's own where it is empty, so a layer that
    returns two outputs can name each; and `count`, how many events it draws, a map's passes say,
    which the legend keys it by, a disc in its colour holding the number (`trackviz.maps`)."""

    style: str = "default"
    provenance: Provenance | None = None
    heading: str = ""
    count: int | None = None

    def __post_init__(self) -> None:
        if self.count is not None and (isinstance(self.count, bool) or not isinstance(
                self.count, (int, np.integer)) or self.count < 0):
            raise ValueError(f"an output's count is a whole number, 0 or more, not "
                             f"{self.count!r}")


@dataclass(frozen=True, eq=False, kw_only=True)
class PerPlayer(Output):
    """A value per player, indexed by player_id: a boolean is a ring round each player it holds
    for, a number a ring widening with its share of `vmax`, or of the largest on the frame when
    None, its figures off the pitch, any other value a word over the player
    (`trackviz.viz.per_player`). A number with a top of its own, a probability say, sets `vmax`,
    so its ring means the same on every frame. Optionally `cells`, a row per player_id, and
    `table`, the columns of `cells` a panel can list, by name, each with its format spec (".1f",
    ".0%", or "" for words as they are), in the order the layer offers them; and `key`, words to a
    value, the samples the panel keys a number's ring by."""

    values: pd.Series
    cells: pd.DataFrame = field(default_factory=pd.DataFrame)
    table: Mapping[str, str] = field(default_factory=dict)
    key: Mapping[str, float] = field(default_factory=dict)
    vmax: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.values, pd.Series):
            raise TypeError("PerPlayer.values must be a Series indexed by player_id")
        if self.vmax is not None and not (np.isfinite(self.vmax) and self.vmax > 0):
            raise ValueError(f"PerPlayer.vmax is a value above 0, got {self.vmax!r}")
        _require(self.cells, tuple(self.table), "PerPlayer.cells, which its table reads,")
        numeric = [c for c, spec in self.table.items() if spec]
        if numeric and not _numbers(self.cells[numeric]):
            raise TypeError("PerPlayer.table columns with a format spec must be numbers")
        if self.key and not _numbers(list(self.key.values())):
            raise TypeError("PerPlayer.key maps words to numbers")


@dataclass(frozen=True, eq=False, kw_only=True)
class PerPair(Output):
    """A value per ordered pair of players, drawn as a lane from the first to the second
    (`trackviz.viz.per_pair`): from_id, to_id, and value in [0, 1], which sets the lane's width.
    Optionally strength in [0, 1], its opacity; edge, the style role its sides are drawn in, or
    two joined by "|", one each side; label, a word for the second player, an edged lane's drawn
    by its receiver by default; `table`, the columns of `pairs` a panel can list, by name, each
    with its format spec (".3f", ".0%", or "" for words as they are), in the order the layer
    offers them; and `key`, words to a value in [0, 1], the samples the panel keys a lane's width
    by, since only the layer knows what its widths stand for."""

    pairs: pd.DataFrame
    table: Mapping[str, str] = field(default_factory=dict)
    key: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        _require(self.pairs, ("from_id", "to_id", "value"), "PerPair.pairs")
        if not _numbers(self.pairs[[c for c in ("value", "strength") if c in self.pairs]]):
            raise TypeError("PerPair.pairs value and strength must be numbers")
        _require(self.pairs, tuple(self.table), "PerPair.pairs, which its table reads,")
        numeric = [c for c, spec in self.table.items() if spec]
        if numeric and not _numbers(self.pairs[numeric]):
            raise TypeError("PerPair.table columns with a format spec must be numbers")
        if self.key and not _numbers(list(self.key.values())):
            raise TypeError("PerPair.key maps words to numbers")


@dataclass(frozen=True, eq=False, kw_only=True)
class Surface(Output):
    """A field over the pitch.

    x (nx,) and y (ny,) are cell centres in metres and values is (ny, nx). A two-team quantity in
    [0, 1] is `diverging` around 0.5, neutral where neither team leads, and `teams` names the team
    at 0 and the team at 1 as the players table does ("home", "away"), so the "kit" style draws
    each end in its team's shirt; a two-sided quantity that is not two teams, one that lowers or
    raises something, is `diverging` too and names the role it draws at 0 and the one at 1 as its
    style, joined by "|" ("danger|safe"), and the words for its two ends as `ends`. A one-team
    quantity is sequential, at full strength at 1, or at `vmax` for one that is not a share, such
    as a field weighed by an xG. `ends` names the legend's bar at 0 and at 1; left None, a
    two-team field's ends are its teams' names and any other "Low" and "High".

    `size`, (ny, nx) in [0, 1] and NaN where a cell has none, is a second quantity per cell, drawn
    as the area of a square in it, so the field is drawn as tiles, each in its value's colour;
    `key`, words to a size, the samples the legend keys a tile's size by.

    `shade`, (ny, nx) in [0, 1], is what something in the way takes of a field, the part of a
    field of view that other players hide, drawn as `shade_style` says: a role's colour under the
    field, "danger" for what is lost to him, the neutral's as a grey halfway to the stage, a
    colour of one's own as "#rrggbb", or "cut", which takes it out of the field itself and lets
    the pitch through. A coloured shade is keyed by `shaded`, its words.

    A cell with no value, NaN, draws nothing. `floor`, in [0, 1), is the share of a one-team
    field's strength that its lowest value takes, for a field that ends somewhere, a field of
    view at its edges: with a floor, a cell that says little still reads apart from one with no
    value, where rising from nothing it would fade into the pitch.
    """

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    diverging: bool = False
    teams: tuple[str, str] | None = None
    vmax: float | None = None
    ends: tuple[str, str] | None = None
    size: np.ndarray | None = None
    key: Mapping[str, float] = field(default_factory=dict)
    shade: np.ndarray | None = None
    shaded: str = ""
    shade_style: str = "neutral"
    floor: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        shape, expected = np.shape(self.values), (len(self.y), len(self.x))
        if shape != expected:
            raise ValueError(f"Surface.values is {shape}, not (ny, nx) = {expected}")
        if not all(_numbers(a) for a in (self.x, self.y, self.values)):
            raise TypeError("Surface.x, y and values must be numbers")
        if self.teams is not None and (len(self.teams) != 2 or len(set(self.teams)) != 2):
            raise ValueError(f"Surface.teams names two different teams, got {self.teams!r}")
        if self.vmax is not None and not (np.isfinite(self.vmax) and self.vmax > 0):
            raise ValueError(f"Surface.vmax is a value above 0, got {self.vmax!r}")
        roles = self.style.split("|")
        if len(roles) > 1 and (not self.diverging or len(roles) != 2 or not all(roles)
                               or self.ends is None):
            raise ValueError(f"a style of two roles, {self.style!r}, is a two-sided field: "
                             "diverging, two roles joined by '|', and its ends named")
        if self.ends is not None and (len(self.ends) != 2
                                      or not all(isinstance(e, str) for e in self.ends)):
            raise ValueError(f"Surface.ends is two words, got {self.ends!r}")
        if self.size is not None:
            if np.shape(self.size) != expected or not _numbers(self.size):
                raise ValueError(f"Surface.size is (ny, nx) = {expected} numbers, like values")
            s = np.asarray(self.size, float)
            if ((s[np.isfinite(s)] < 0) | (s[np.isfinite(s)] > 1)).any():
                raise ValueError("Surface.size is a share of a cell's area, in [0, 1]")
        if self.key and not _numbers(list(self.key.values())):
            raise TypeError("Surface.key maps words to numbers")
        if self.shade is not None:
            if self.size is not None or not (self.shaded or self.shade_style == "cut"):
                raise ValueError("Surface.shade is a field's, not a tiled one's, and `shaded` "
                                 "says in words what a coloured one is")
            if np.shape(self.shade) != expected or not _numbers(self.shade):
                raise ValueError(f"Surface.shade is (ny, nx) = {expected} numbers, like values")
            if (np.nanmin(self.shade) < 0) | (np.nanmax(self.shade) > 1):
                raise ValueError("Surface.shade is a share, in [0, 1]")
        if not 0 <= self.floor < 1 or (self.floor and (self.diverging or self.size is not None)):
            raise ValueError("Surface.floor is a share in [0, 1) of a one-team field's strength, "
                             "not a two-sided or a tiled one's")


@dataclass(frozen=True, eq=False, kw_only=True)
class PerFrame(Output):
    """One value for the frame, a point of the timeline's curve (`trackviz.viz.timeline`), NaN
    where the frame has none. `vmax` is the axis's far end, the largest of the curve when None;
    `rising` False draws a quantity where less means more, a time to arrive say, with 0 on top;
    `unit` follows each value the axis writes ("s")."""

    value: float
    vmax: float | None = None
    rising: bool = True
    unit: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.ndim(self.value) != 0 or not _numbers(self.value):
            raise TypeError("PerFrame.value must be a single number")
        if self.vmax is not None and not (np.isfinite(self.vmax) and self.vmax > 0):
            raise ValueError(f"PerFrame.vmax is a value above 0, got {self.vmax!r}")


@dataclass(frozen=True, eq=False, kw_only=True)
class Paths(Output):
    """Trajectories drawn as trails: player_id, frame_id, x, y and optionally z, vx and vy. Points
    after the context's frame are what happened next and are drawn faded; vx and vy, in m/s, are a
    point's velocity, drawn as an arrow at the context's frame and NaN where none is drawn. `bold`
    is for a few paths that are the figure's point, a player's runs say: drawn wider than a trail
    behind every player, and what happened next stronger (`trackviz.style.BOLD`). An optional
    strength in [0, 1], one per path, scales every opacity it is drawn at, as a lane's strength
    sets its own, so a path can recede off the moment it is drawn for.

    A player's points are one path. An optional `path` column, an id per path such as the event it
    draws, splits them into several, a player's runs over a match say, each drawn as a path of its
    own (`keys`)."""

    points: pd.DataFrame
    bold: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        _require(self.points, ("player_id", "frame_id", "x", "y"), "Paths.points")
        coords = [c for c in ("x", "y", "z", "vx", "vy", "strength") if c in self.points]
        if not _numbers(self.points[coords].to_numpy()):
            raise TypeError("Paths.points x, y, z, vx, vy and strength must be numbers")
        if "path" in self.points and self.points["path"].isna().any():
            raise ValueError("Paths.points path names each point's path: none is missing")
        if "strength" in self.points:
            s = self.points["strength"].to_numpy(float)
            if not ((s >= 0) & (s <= 1)).all():
                raise ValueError("Paths.points strength is in [0, 1]")
            if (self.points.groupby(self.keys)["strength"].nunique() > 1).any():
                raise ValueError("Paths.points strength is one per path, the same on its points")
        if ("vx" in self.points) != ("vy" in self.points):
            raise ValueError("Paths.points carries a velocity as both vx and vy, or neither")

    @property
    def keys(self) -> list[str]:
        """The columns that name a path: player_id, and path where the points carry one."""
        return ["player_id", "path"] if "path" in self.points else ["player_id"]


@dataclass(frozen=True, eq=False)
class Mark:
    """One piece of geometry tied to an event or to the frame. xy is (n, 2) or (n, 3) in metres;
    `text` is a label's words, and on any other kind the words the legend keys it by; `team`
    ("home" or "away") is whose it is, which the "kit" style draws it in; `angle` turns a label,
    in degrees anticlockwise. An arrow is a line with a head at its last point, a pass or a shot
    say. `glyph` is how a point is drawn: a dot, a star, which singles out one position, an ideal
    one say, or a disc as large as a player's token holding its `number`, a shirt's say."""

    kind: Literal["point", "label", "line", "polygon", "arrow"]
    xy: np.ndarray
    text: str = ""
    event_id: str | None = None
    team: str | None = None
    angle: float = 0.0
    glyph: Literal["dot", "star", "disc"] = "dot"
    number: str = ""

    def __post_init__(self) -> None:
        need = {"point": 1, "label": 1, "line": 2, "polygon": 3, "arrow": 2}.get(self.kind)
        shape = np.shape(self.xy)
        if need is None:
            raise ValueError(f"unknown mark kind {self.kind!r}")
        if self.glyph not in ("dot", "star", "disc") or (self.glyph != "dot"
                                                         and self.kind != "point"):
            raise ValueError(f"a glyph is a point's, 'dot', 'star' or 'disc', not a "
                             f"{self.kind}'s {self.glyph!r}")
        if bool(self.number) != (self.glyph == "disc"):
            raise ValueError("a disc holds its number, and only a disc has one")
        if len(shape) != 2 or shape[1] not in (2, 3) or shape[0] < need:
            raise ValueError(f"a {self.kind} needs at least {need} points of 2 or 3 coordinates, "
                             f"got shape {shape}")
        if not _numbers(self.xy):
            raise TypeError(f"a {self.kind}'s coordinates must be numbers")


@dataclass(frozen=True, eq=False, kw_only=True)
class Marks(Output):
    """Points, labels, lines, arrows and polygons tied to events: a line, a pass, a hull, a word,
    a shirt number in a disc."""

    marks: tuple[Mark, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not all(isinstance(m, Mark) for m in self.marks):
            raise TypeError("Marks.marks must be a tuple of Mark")


OUTPUT_TYPES = (PerPlayer, PerPair, Surface, PerFrame, Paths, Marks)


class Layer(ABC):
    """One model's visual. A subclass sets the class attributes below and implements `compute`.

    name        unique across the package and its plugins; what `layers=[...]` refers to
    citation    the paper, provider or library the numbers come from
    licence     of the model or of the code wrapped
    verdict     WRAP, a maintained library's model called; IMPLEMENT, a paper's model written here
                where nothing maintained does it; PROVIDER, the provider's own values drawn
    provenance  measured, provider model, derived or estimated
    recomputes  whether it is offered on a frame where a player has been moved
    pinned_by   the tests that pin its numbers to its paper, its reference implementation or the
                provider's own values, as pytest node ids from the repository's root; with the
                citation, the licence and the verdict they are its validation card (`cards`). A
                layer shipped here names one at least, and a plugin may leave it empty
    whole       drawn whole whoever a figure picks to draw for (`trackviz.viz.who`), for a
                reading of both teams at once that one player's part would misread, Law 11's line
                and the positions it sets; False by default
    """

    name: ClassVar[str]
    citation: ClassVar[str]
    licence: ClassVar[str]
    verdict: ClassVar[Verdict]
    provenance: ClassVar[Provenance]
    recomputes: ClassVar[bool]
    pinned_by: ClassVar[tuple[str, ...]] = ()
    whole: ClassVar[bool] = False

    @abstractmethod
    def compute(self, ctx: Context) -> Output | tuple[Output, ...]:
        """The layer's output at the context's frame."""

    def title(self, ctx: Context) -> str:
        """The standard title of a figure of this layer at the context's frame: what the picture
        shows, in a few words, never the model's name, which the caption carries (`credit`). A
        title given to the canvas wins over it."""
        return self.name.replace("_", " ").capitalize()

    def credit(self) -> str:
        """The figure's caption when none is written (`trackviz.viz.canvas`): where the picture
        comes from, in plain words, "Pitch control by databallpy", never an author and a year, so
        a reader sees which model drew it (Kennedy et al. 2016; Brewer et al. 2025); "" for
        none."""
        return ""

    def absent(self, ctx: Context) -> tuple[str, ...]:
        """What the layer shows on a real frame and leaves out of the context's moved one, each in
        the legend's words, "xT and xPass by SkillCorner" say, so the figure can say what a moved
        frame lacks (`trackviz.viz.canvas.figure`). A layer that does not recompute is listed
        whole and needs none; () by default."""
        return ()

    def credit_on(self, ctx: Context) -> str:
        """The layer's credit at the context's frame, which a figure's caption takes: `credit`,
        unless a moved frame leaves out part of what that names, as `absent` says, since a
        caption names only what is drawn."""
        return self.credit()


def run(layer: Layer, ctx: Context) -> tuple[Output, ...]:
    """The layer's outputs at one frame, as a renderer draws them.

    Nothing when players have been moved and the layer does not recompute. Everything computed on
    a moved frame is tagged moved; otherwise an output left without a provenance takes the
    layer's.
    """
    if ctx.moved and not layer.recomputes:
        return ()
    result = layer.compute(ctx)
    outputs = result if isinstance(result, tuple) else (result,)
    for o in outputs:
        if not isinstance(o, OUTPUT_TYPES):
            raise TypeError(f"layer {layer.name!r} returned {type(o).__name__}, not one of "
                            f"{', '.join(t.__name__ for t in OUTPUT_TYPES)}")
        if o.provenance not in (None, *_DECLARABLE):
            raise ValueError(f"layer {layer.name!r} returned provenance {o.provenance!r}: an "
                             f"output declares {', '.join(_DECLARABLE)} or none, and `run` sets "
                             "moved")
    return tuple(replace(o, provenance="moved" if ctx.moved else o.provenance or layer.provenance)
                 for o in outputs)


_BUILT_IN: dict[str, type[Layer]] = {}
_DECLARED = {"name": str, "citation": str, "licence": str, "verdict": str, "provenance": str,
             "recomputes": bool}


def register(cls: type[Layer]) -> type[Layer]:
    """Class decorator for the layers shipped in this package, each with its validation card."""
    _check(cls, "trackviz")
    if not cls.pinned_by:
        raise TypeError(f"trackviz: layer {cls.__name__} names no test that pins it (pinned_by)")
    if cls.name in _BUILT_IN:
        raise ValueError(f"layer {cls.name!r} is registered twice in trackviz")
    _BUILT_IN[cls.name] = cls
    return cls


def available() -> dict[str, type[Layer]]:
    """Every layer by name: the package's own and those declared by other packages under the entry
    point group, looked up on each call, which finds a plugin installed after import."""
    for module in SHIPPED:
        import_module(module)
    found = dict(_BUILT_IN)
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
        except Exception as e:
            raise ImportError(f"layer plugin {ep.name} = {ep.value} failed to load: {e}") from e
        _check(cls, ep.value)
        if cls.name in found:
            raise ValueError(f"layer name {cls.name!r} from {ep.value} is already taken")
        found[cls.name] = cls
    return found


def get(name: str, **options: object) -> Layer:
    """An instance of the layer called `name`, built with the layer's own keyword `options`."""
    layers = available()
    if name not in layers:
        raise KeyError(f"no layer {name!r}; available: {', '.join(sorted(layers)) or 'none'}")
    return layers[name](**options)


def cards() -> str:
    """Every registered layer's validation card as text, the package's and each plugin's, by name:
    where its numbers come from and the tests that pin them, or that a plugin gives none."""
    blocks = []
    for name, cls in sorted(available().items()):
        pinned = cls.pinned_by or ("no validation card",)
        rows = [("citation", cls.citation), ("licence", cls.licence), ("verdict", cls.verdict),
                ("provenance", cls.provenance), ("recomputes", "yes" if cls.recomputes else "no"),
                ("pinned by", pinned[0]), *(("", t) for t in pinned[1:])]
        blocks.append("\n".join([name, *(f"  {k:<11}{v}" for k, v in rows)]))
    return "\n\n".join(blocks)


def _check(cls: object, origin: str) -> None:
    """Refuse a layer that is not concrete or does not declare where its numbers come from."""
    if not (isinstance(cls, type) and issubclass(cls, Layer)) or inspect.isabstract(cls):
        raise TypeError(f"{origin}: {cls!r} is not a concrete trackviz Layer")
    missing = [a for a, kind in _DECLARED.items()
               if not isinstance(getattr(cls, a, None), kind) or getattr(cls, a) == ""]
    if missing:
        raise TypeError(f"{origin}: layer {cls.__name__} does not declare {', '.join(missing)}")
    if cls.verdict not in get_args(Verdict):
        raise ValueError(f"{origin}: verdict {cls.verdict!r} is not one of {get_args(Verdict)}")
    if cls.provenance not in _DECLARABLE:
        raise ValueError(f"{origin}: provenance {cls.provenance!r} is not one of "
                         f"{', '.join(_DECLARABLE)}")
    if not (isinstance(cls.pinned_by, tuple)
            and all(isinstance(t, str) and "::" in t for t in cls.pinned_by)):
        raise TypeError(f"{origin}: layer {cls.__name__}'s pinned_by is a tuple of pytest node "
                        f"ids, 'tests/test_x.py::test_y', got {cls.pinned_by!r}")


def _numbers(a: object) -> bool:
    """Whether every entry is a boolean, an integer or a real number."""
    return np.asarray(a).dtype.kind in "biuf"


def _require(df: pd.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} lacks {', '.join(missing)}")


if __name__ == "__main__":
    # run as a script this file is `__main__`, and the layers register in `trackviz.layers`
    from trackviz import layers
    print(layers.cards())
