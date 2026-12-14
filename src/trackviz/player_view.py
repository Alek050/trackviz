"""The player's view in 2D: Bekkers' vision field for one player, what he resolves around him and
what the others hide (`trackviz.vision`), drawn as a field in the vision's colour that ends where
his field of view does, what the others hide cut out of it or drawn in a colour, with the edges
of his field of view and a ring round him.

The head points where the body pose measures it in the matches that carry pose, smoothed as the
package draws angles (`orientation.smooth_angles`) and, on a tracking frame between two pose
frames, read halfway round the circle between them. Where the pose does not see the player, the
head is estimated from his direction of travel (`orientation.from_velocity`, which holds the last
direction while he stands), and a player who has not moved faces the ball. The others hide what
lies behind them, each a torso facing where his shoulders do, measured or estimated the same way.
A measured head draws the edges solid and an estimated one dashed, with the word in the legend,
since dashed means not real; the field itself is the same model either way. The observer's speed is
the one a model reads, causal, the centred where that is missing
(`trackviz.pitch_control.velocities`).

The player is the one asked for, else the one on the ball, else the one nearest the ball.

The passing options in view (`OptionsInView`) read the same field for the passer: how well he
sees each option's region, Arbués-Sangüesa et al. 2020's disc round the receiver joined to a tube
from the passer, the field's mean over it, drawn as a ring on the receiver. At the pass, the
possession's passing moment (`Scene.passing_moment`), it says which options he could see when he
passed.

    out = layers.run(layers.get("vision"), scene.at(28184))
    rings = layers.run(layers.get("options_in_view"), scene.at(28168))
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import events, orientation, passing_options, pose, style, vision
from .layers import Context, Layer, Mark, Marks, Output, PerPlayer, Surface, register
from .pitch_control import velocities

HOLD_S = 3.0        # seconds of a player's run read to hold his last direction while he stands
# the grid a figure draws the field on: at the model's own 3 cells per metre a shadow's edge
# steps like a staircase (docs/research/checks/vision_shade.py)
CELLS_PER_METRE = 10.0
# the share of the field's strength a point at the edge of his view takes, set by eye on the
# dark stage: rising from nothing, what he saw little of read as the pitch itself, and under 0.3
# a shadow cut out of the far end of his view did not show (docs/research/checks/vision_shade.py)
FLOOR = 0.30
HIDDEN = "Hidden by others"
# Arbués-Sangüesa et al. 2020, Formula 10: a disc of radius 5/W round the receiver joined to a tube
# 2/W wide from the passer, W their map's width of 104 cells, so 5 m and 2 m
DISC_M, TUBE_M = 5.0, 2.0
# the lattice a region is averaged on; how far one twice as fine moves a value is measured by
# docs/research/checks/options_in_view.py
STEP_M = 0.25
IN_VIEW = "In view"
IN_VIEW_KEY = {"In view 25%": 0.25, "50%": 0.5, "100%": 1.0}


@lru_cache(maxsize=2)
def measured(match_id: int) -> pd.DataFrame:
    """The match's head and shoulder angles from the pose, smoothed, indexed by pose frame and
    player; empty for a match without pose, or with no open data on disk to read it from."""
    try:
        has = int(match_id) in pose.matches()
    except FileNotFoundError:
        has = False
    if not has:
        return pd.DataFrame(columns=["head_angle", "shoulder_angle"])
    a = pose.load_angles(match_id)
    for col in ("head_angle", "shoulder_angle"):
        a[col] = orientation.smooth_angles(a[col], a["pose_frame_id"], a["player_id"])
    return a.set_index(["pose_frame_id", "player_id"])[["head_angle", "shoulder_angle"]]


def from_pose(ctx: Context, column: str) -> pd.Series:
    """Each player's `column` angle at the context's frame from the pose, read halfway round the
    circle between the two pose frames either side of it; missing where the pose has not both."""
    a = measured(int(ctx.match.match_id))
    ids = ctx.players["player_id"].to_numpy()
    if a.empty:
        return pd.Series(np.nan, index=ids)
    at = float(pose.pose_frame(int(ctx.frame["frame_id"])))
    lo, hi = int(np.floor(at)), int(np.ceil(at))
    w = at - lo
    angle = [a[column].reindex(pd.MultiIndex.from_product([[f], ids])).to_numpy()
             for f in (lo, hi)]
    s = (1 - w) * np.sin(angle[0]) + w * np.sin(angle[1])
    c = (1 - w) * np.cos(angle[0]) + w * np.cos(angle[1])
    return pd.Series(np.arctan2(s, c), index=ids)


def from_run(ctx: Context) -> pd.Series:
    """Each player's direction of travel at the context's frame, held over the last HOLD_S
    seconds of his run while he stands, and towards the ball where he has not moved."""
    p = ctx.players
    if ctx.scene is not None and not ctx.moved:
        fr = ctx.scene.frames
        c, t = float(ctx.frame["clock_s"]), int(ctx.frame["frame_id"])
        first = fr.loc[(fr["period"] == ctx.frame["period"]) & (fr["clock_s"] >= c - HOLD_S)
                       & (fr["frame_id"] <= t), "frame_id"].min()
        p = ctx.scene.between(int(first), t)
    est = orientation.from_velocity(p, 1.0)
    now = p["frame_id"].to_numpy() == int(ctx.frame["frame_id"])
    angle = pd.Series(est["head_angle"].to_numpy()[now], index=p["player_id"].to_numpy()[now])
    angle = angle.reindex(ctx.players["player_id"].to_numpy())
    ball = ctx.frame[["ball_x", "ball_y"]].to_numpy(float)
    xy = ctx.players[["x", "y"]].to_numpy(float)
    to_ball = np.arctan2(ball[1] - xy[:, 1], ball[0] - xy[:, 0])
    return angle.fillna(pd.Series(to_ball, index=angle.index))


def observer(ctx: Context, player: int | None) -> int | None:
    """The player asked for, else the one on the ball, else the one nearest the ball; None where
    the frame has neither."""
    ids = set(ctx.players["player_id"])
    if player is not None:
        return player if player in ids else None
    carrier = events.carrier(ctx.events)
    if carrier in ids:
        return carrier
    ball = ctx.frame[["ball_x", "ball_y"]].to_numpy(float)
    if not np.isfinite(ball).all():
        return None
    d = np.hypot(*(ctx.players[["x", "y"]].to_numpy(float) - ball).T)
    return int(ctx.players["player_id"].to_numpy()[int(np.argmin(d))])


def inputs(ctx: Context, me: int, causal: bool = True) -> tuple[float, bool, float, np.ndarray]:
    """What the vision model reads at the context's frame for the player `me`: where his head
    points, in radians, whether the pose measures it, his speed in m/s, and the direction every
    player of the frame faces, in the players table's order, his own included."""
    p = ctx.players
    heads, shoulders = from_pose(ctx, "head_angle"), from_pose(ctx, "shoulder_angle")
    run = from_run(ctx)
    seen = bool(np.isfinite(heads[me]))
    vx, vy = velocities(p, causal)
    i = int(np.flatnonzero(p["player_id"].to_numpy() == me)[0])
    return (float(heads[me] if seen else run[me]), seen,
            float(np.nan_to_num(np.hypot(vx[i], vy[i]))), shoulders.fillna(run).to_numpy())


def edges(x: float, y: float, head: float, half: float, length: float,
          width: float) -> list[np.ndarray]:
    """The two edges of a field of view from (x, y), `half` radians either side of `head`, each
    to where it leaves the pitch of `length` by `width` metres."""
    out = []
    for a in (head - half, head + half):
        u = np.array([np.cos(a), np.sin(a)])
        reach = [((np.sign(u[k]) * size / 2 - (x, y)[k]) / u[k]) for k, size in
                 ((0, length), (1, width)) if abs(u[k]) > 1e-12]
        out.append(np.array([[x, y], [x, y] + u * max(min(reach), 0.0)]))
    return out


@register
class PlayerVision(Layer):
    """What one player can see at the frame: a Surface of Bekkers' vision field, the edges of his
    field of view as one Marks, solid where the pose measures his head and dashed where it is
    estimated, and a ring round him as one PerPlayer.

    player     the player whose view it is; None for the one on the ball, else the one nearest
               the ball
    occlusion  what the others hide; False for the field of view alone
    shade      how what they hide is drawn inside his field of view (`Surface.shade_style`):
               "cut", the pitch showing through the field; a meaning's colour, "danger" the red
               of what is bad and "neutral" a grey; a colour of one's own, "#rrggbb"; False, the
               field alone, fainter where they hide it
    floor      the share of the field's strength at the edge of his view (`Surface.floor`); 0
               fades it into the pitch
    cells      the field's cells per metre
    field      the field itself; False draws the edges and the ring alone, a second player's
               view beside a first's
    edges      the edges of the field of view
    ring       a ring round the player whose view it is
    causal     the velocity a model reads for his speed; False takes the centred one
    """

    name = "vision"
    citation = ("Bekkers 2026, Wide Open Gazes: Quantifying Visual Exploratory Behavior in Soccer "
                "with Pose Enhanced Positional Data (MIT Sloan SSAC), ported from its reference "
                "implementation under BSD-3")
    licence = "BSD-3-Clause"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_player_view.py::"
        "test_the_field_is_bekkers_model_for_a_head_that_follows_the_run",
        "tests/test_vision.py::test_the_field_of_view_follows_formulas_1_to_3",
    )

    def __init__(self, player: int | None = None, occlusion: bool = True, edges: bool = True,
                 ring: bool = True, causal: bool = True, shade: str | bool = "cut",
                 floor: float = FLOOR, cells: float = CELLS_PER_METRE,
                 field: bool = True) -> None:
        if not cells > 0:
            raise ValueError("cells is cells per metre, above 0")
        if shade is True or not (shade in (False, "cut", *style.MEANINGS, *style.ROLES)
                                 or str(shade).startswith("#")):
            raise ValueError(f"shade is 'cut', a meaning or a role ('danger', 'neutral'), a "
                             f"'#rrggbb' colour or False, not {shade!r}")
        self.player, self.occlusion, self.edges, self.ring = player, occlusion, edges, ring
        self.causal, self.shade, self.floor, self.cells = causal, shade, floor, cells
        self.field = field

    def credit(self) -> str:
        return "Vision field by trackviz, ported from Wide Open Gazes"

    def title(self, ctx: Context) -> str:
        me = observer(ctx, self.player)
        if me is None:
            return "No player to see from at this frame"
        if self.player is not None:
            return "What one player can see"
        if me == events.carrier(ctx.events):
            return "What the player on the ball can see"
        return "What the player nearest the ball can see"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        me = observer(ctx, self.player)
        if me is None:
            return (Marks(marks=(), style="vision"),)
        p = ctx.players
        ids = p["player_id"].to_numpy()
        head, seen, speed, facing = inputs(ctx, me, self.causal)
        i = int(np.flatnonzero(ids == me)[0])
        length, width = ctx.match.pitch_length, ctx.match.pitch_width
        v = vision.Vision(float(p["x"].iat[i]), float(p["y"].iat[i]), head, speed,
                          (length, width), cells_per_metre=self.cells)
        out: list[Output] = []
        if self.field:
            out.append(self._field(v, p[ids != me], facing[ids != me]))
        kind = "measured" if seen else "estimated"
        word = "measured" if seen else "estimated from the run"
        if self.edges:
            lines = edges(v.x, v.y, head, v.half_angle, length, width)
            out.append(Marks(marks=tuple(Mark("line", xy, text=f"Head direction, {word}")
                                         for xy in lines),
                             style="vision", provenance=kind, heading="Field of view"))
        if self.ring:
            out.append(PerPlayer(values=pd.Series({me: True}), style="vision",
                                 heading="Whose view"))
        return tuple(out) or (Marks(marks=(), style="vision"),)

    def _field(self, v: vision.Vision, others: pd.DataFrame, facing: np.ndarray) -> Surface:
        """The vision field over the observer's field of view, nothing past its edges, with
        what the `others`, facing `facing`, hide of it as its shade."""
        open_ = v.field_of_view()
        inside = open_ > 0
        field, hidden = np.where(inside, open_, np.nan), None
        if self.occlusion:
            left = v.occlusions(others["x"].to_numpy(float), others["y"].to_numpy(float), facing)
            field = field * left
            if self.shade:
                # 1 where the others hide as much as the model lets a player hide
                hidden = np.where(inside, (1 - left) / v.max_occlusion_alpha, 0.0).clip(0, 1)
        return Surface(x=v.gx[0], y=v.gy[:, 0], values=field, style="vision",
                       heading="What the player can see", floor=self.floor, shade=hidden,
                       shaded=HIDDEN if hidden is not None else "",
                       shade_style=self.shade or "neutral")


def region(passer: np.ndarray, receiver: np.ndarray, pitch: tuple[float, float],
           step: float = STEP_M) -> np.ndarray:
    """(n, 2) the points `step` metres apart of a pass's region after Arbués-Sangüesa et al. 2020
    (Formula 10): a disc of DISC_M round the receiver joined to a tube TUBE_M wide from the passer
    to him, inside the pitch of (length, width), as their map is."""
    a, b = np.asarray(passer, float), np.asarray(receiver, float)
    lo, hi = np.minimum(a, b) - DISC_M, np.maximum(a, b) + DISC_M
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + step / 2, step),
                         np.arange(lo[1], hi[1] + step / 2, step))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    d = b - a
    along = (p - a) @ d / max(float(d @ d), 1e-12)
    tube = (along >= 0) & (along <= 1) & (np.hypot(*(p - a - along[:, None] * d).T) <= TUBE_M / 2)
    disc = np.hypot(*(p - b).T) <= DISC_M
    on = (np.abs(p[:, 0]) <= pitch[0] / 2) & (np.abs(p[:, 1]) <= pitch[1] / 2)
    return p[(tube | disc) & on]


def passer(ctx: Context, options: pd.DataFrame) -> int | None:
    """Whose the live `options` are: the player on the ball, else the one who had it when the
    latest of them began; None where there is none."""
    if options.empty:
        return None
    carrier = events.carrier(ctx.events)
    if carrier in set(options["player_in_possession_id"].astype(int)):
        return carrier
    return int(options.sort_values("frame_start", kind="stable")["player_in_possession_id"].iat[-1])


@register
class OptionsInView(Layer):
    """How well the passer sees each passing option at the frame: one PerPlayer, a ring on each
    receiver in the vision's colour, as wide as the value, with the value in the table beside the
    pitch.

    The value is Arbués-Sangüesa et al. 2020's per receiver (Formula 10), the mean of a surface
    over a disc round the receiver joined to a tube from the passer (`region`), and the surface is
    the passer's vision field with what the others hide, the model the vision layer draws, read
    point by point (`Vision.at`): 1 only where the whole region lies straight along his head and
    near, falling with distance and angle, 0 where none of it is in view. Drawn at the pass, the
    possession's passing moment, it says which options he could see when he passed; an option he
    did not choose has a passing moment of its own, its peak.

    The head is the one the pose measures; one estimated from the run often puts an option on
    the other side of a value of 0.5, most of all for a passer who stands
    (docs/research/checks/options_in_view.py), so the layer draws nothing there unless
    `estimated` asks for it, and then dashed, as not real, and its legend says so. Where the head
    stopped before the pass is not read: on the 25 fps pose those stops follow running speed
    (docs/research/checks/head_stops.py).

    occlusion  what the others hide; False for the field of view alone
    estimated  the value where the head is estimated from the run too, dashed
    step       metres between the points a region is averaged on
    causal     the velocity a model reads for his speed; False takes the centred one
    """

    name = "options_in_view"
    citation = ("Arbués-Sangüesa et al. 2020, Using Player's Body-Orientation to Model Pass "
                "Feasibility in Soccer (CVPR Workshops), Formula 10, on Bekkers 2026's vision "
                "field; passing options by SkillCorner (Dynamic Events specification, p. 7)")
    licence = "BSD-3-Clause"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = (
        "tests/test_options_in_view.py::"
        "test_on_a_pose_match_each_share_matches_a_hand_computation",
    )

    def __init__(self, occlusion: bool = True, estimated: bool = False, step: float = STEP_M,
                 causal: bool = True) -> None:
        if not step > 0:
            raise ValueError("step is metres between points, above 0")
        self.occlusion, self.estimated, self.step, self.causal = occlusion, estimated, step, causal

    def credit(self) -> str:
        return "Passing options by SkillCorner, in view by trackviz"

    def title(self, ctx: Context) -> str:
        o = passing_options.live(ctx)
        me = passer(ctx, o)
        if me is None:
            return "No passing options at this moment"
        if not (self.estimated or inputs(ctx, me, self.causal)[1]):
            return "No measured head to see the options from"
        return "Passing options in view"

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        o = passing_options.live(ctx)
        me = passer(ctx, o)
        if me is None:
            return (Marks(marks=(), style="vision"),)
        head, seen, speed, facing = inputs(ctx, me, self.causal)
        if not (seen or self.estimated):
            return (Marks(marks=(), style="vision"),)
        o = o[o["player_in_possession_id"].astype(int) == me].sort_values("frame_start",
                                                                            kind="stable")
        receivers = o["player_id"].astype(int).drop_duplicates(keep="last").to_numpy()
        p = ctx.players
        ids, xy = p["player_id"].to_numpy(), p[["x", "y"]].to_numpy(float)
        pitch = (ctx.match.pitch_length, ctx.match.pitch_width)
        v = vision.Vision(*xy[ids == me][0], head, speed, pitch)
        others = (ids != me) if self.occlusion else np.zeros(len(ids), bool)
        value = []
        for r in receivers:
            pts = region(xy[ids == me][0], xy[ids == r][0], pitch, self.step)
            seen_at = v.at(pts[:, 0], pts[:, 1], xy[others, 0], xy[others, 1], facing[others])
            value.append(float(seen_at.mean()) if len(pts) else 0.0)
        heading = "Passing options in view" + ("" if seen else ", head estimated from the run")
        return (PerPlayer(values=pd.Series(value, index=receivers), vmax=1.0, style="vision",
                          heading=heading, cells=pd.DataFrame({IN_VIEW: value}, index=receivers),
                          table={IN_VIEW: ".0%"}, key=IN_VIEW_KEY,
                          provenance=None if seen else "estimated"),)
