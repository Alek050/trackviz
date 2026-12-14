"""A player's probabilistic field of view, and what the other players hide from it.

Two surfaces over the pitch, both in [0, 1] and both from the observer's point of view:

  field_of_view()  how well player i resolves each location, given where the head points and how
                   fast the body moves: a binary 120-degree wedge times a radial and an angular
                   Gaussian (Formulas 1-3).
  occlusions()     how much the other players block that view. Each occluder is a rectangular torso
                   whose angular width, seen from the observer, depends on which way it faces.
  compute()        their product, the vision map, on the grid that draws it.
  at()             the same product at given points, from the formulas themselves, and for points
                   given a height, only inside the field in elevation.
  sample()         a drawn surface read at pitch coordinates, at the nearest cell.
  frame_maps()     every player's vision map of one frame at once, through torch on the GPU when
                   there is one.

The grid divides each shadow by its largest cell, as the reference does, so a shadow thinner than a
cell still draws at full depth; `at` evaluates the formulas with no grid, and is what a number about
a point reads (docs/research/checks/vision_resolution.py).

Ported from Joris Bekkers, "Wide Open Gazes: Quantifying Visual Exploratory Behavior in Soccer with
Pose Enhanced Positional Data", MIT Sloan SSAC 2026. The reference implementation is
github.com/USSoccerFederation/ssac26_visual_exploratory_behavior under the BSD 3-Clause Licence
(Copyright (c) 2025 UnravelSports), redistributed here with attribution as that licence allows; the
full notice is in LICENSE.md. Line references below are to its src/vision.py at commit 9c4b37c.

Where this port departs from the reference, and why:

  COORDINATES  metres from the centre spot on each match's own pitch, with exact positions. The
               reference works on a corner-origin grid and snaps the observer to a cell.
  C_A          the angular speed coefficient follows the reference code (0.03, :125-126), not
               Formula 13 of the paper, which prints `min(0.3 v + 0.2, 0.5)`: the paper's own
               Figure 2, read back into values, was drawn with 0.03
               (docs/research/checks/vision_figure2.py).
  TORSO        the torso's width lies across the direction it faces, as the paper (section 3.1.2)
               and the reference README describe and as the reference's own shoulder placement
               assumes. Its `_apparent_width_vec` turns the rectangle the other way, so there a
               player seen chest-on hides half of what one seen side-on hides.
  TORSO SIZE   the paper's torso, from its symbol table (Appendix A): 0.5 m across the shoulders
               and 0.3 m deep. The reference code builds one 1.8 m wide and half as deep, with no
               reason given in its code or README; pass human_width_m=1.8, human_depth_m=0.9 for
               the reference's shadows. The pose's shoulder span, joint centre to joint centre,
               sits inside the paper's outline as a joint centre should
               (docs/data_specs/orientation_error.md).
  UNITS        torso sizes stay in metres at any resolution. The reference multiplies its width by
               the grid resolution before measuring it against positions in metres, so at its own
               three cells per metre every torso is 5.4 m wide.
  VERTICAL     the reference is a plan and carries no height. `at` takes one for each point and
               then counts the point only inside the field in elevation, VERTICAL_UP_DEG over and
               VERTICAL_DOWN_DEG under where the head points, a step as the wedge is. They are
               the peripheral field of one eye in steady fixation, "60 degrees upward, and 75
               degrees downward" (Spector, "Visual Fields", Clinical Methods, 3rd edition, 1990,
               chapter 116), from the sentence that gives it 60 degrees towards the nose, the
               wedge's half angle. Three things are assumed that the source does not say: that
               two eyes see as high and as low as one, that the head stands in for the gaze in
               elevation as it does in the plan, and that elevation and azimuth can be read
               apart, a point's elevation from the eyes less the head's pitch. The shadows stay
               the plan's, a torso hiding what lies behind it at any height. A change to the
               model, made only where a height is given: every map, and every number read with
               no height, is the plan's.

Everything else follows the reference. Its 150 m wedge radius is left out because no pitch is that
long corner to corner. The constants and their sources: VISION_ANGLE_DEG is binocular vision, which
the paper cites to Henson, "Visual Fields" (OUP, 1993), with the head standing in for gaze because
about 92% of gaze shifts follow it (Fang et al., 2015); in football scanning the eyes do most of a
gaze shift (Saito, Kizuka & Ono, bioRxiv 2025), so a map shows where the head points, not what the
eyes fixed. SIGMA_R_M and SIGMA_A_RAD are :121; the radial speed coefficients are Formula 14 and
:122-123; MAX_OCCLUSION_ALPHA and OCCLUSION_SIGMA_RAD are :24 and :273; CELLS_PER_METRE is the
resolution of the reference's own video renderer (dataset.py:69).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .orientation import wrap

VISION_ANGLE_DEG = 120.0
SIGMA_R_M, SIGMA_A_RAD = 75.0, 0.4
ANGULAR_SPEED_GAIN, ANGULAR_SPEED_BASE, ANGULAR_SPEED_CAP = 0.03, 0.2, 0.5
RADIAL_SPEED_GAIN, RADIAL_SPEED_BASE, RADIAL_SPEED_CAP = 0.25, 0.1, 2.6
HUMAN_WIDTH_M, HUMAN_DEPTH_M = 0.5, 0.3
MAX_OCCLUSION_ALPHA, OCCLUSION_SIGMA_RAD = 0.7, 0.2
CELLS_PER_METRE = 3.0
VERTICAL_UP_DEG, VERTICAL_DOWN_DEG = 60.0, 75.0     # Spector 1990, one eye's peripheral field


@dataclass
class Vision:
    """One player's vision over one frame.

    x, y        observer position, metres from the centre spot
    head_angle  where the head points, radians counter-clockwise from +x. Measured from pose where
                the match has it and estimated from velocity elsewhere; the caller keeps track of
                which, because the drawing layer encodes them differently.
    speed       metres per second; narrows both Gaussians
    pitch       (length, width) of this match in metres, from its match sheet
    eye_z       the eyes' height over the pitch in metres, and `head_pitch`, where the head points
                over the horizon in radians: read by `at` alone, for points given a height
    """

    x: float
    y: float
    head_angle: float
    speed: float
    pitch: tuple[float, float]
    cells_per_metre: float = CELLS_PER_METRE
    human_width_m: float = HUMAN_WIDTH_M
    human_depth_m: float = HUMAN_DEPTH_M
    max_occlusion_alpha: float = MAX_OCCLUSION_ALPHA
    eye_z: float | None = None
    head_pitch: float = 0.0

    def __post_init__(self) -> None:
        length, width = self.pitch
        self.nx = int(round(length * self.cells_per_metre))
        self.ny = int(round(width * self.cells_per_metre))
        self.half_angle = np.deg2rad(VISION_ANGLE_DEG) / 2.0
        self.gx, self.gy = np.meshgrid(np.linspace(-length / 2, length / 2, self.nx),
                                       np.linspace(-width / 2, width / 2, self.ny))   # (ny, nx)
        self.dx, self.dy = self.gx - self.x, self.gy - self.y

    @staticmethod
    def _gaussian(c: ArrayLike, a: ArrayLike, sigma: float) -> np.ndarray:
        return np.exp(-c * (a / sigma) ** 2)

    def _field_of_view(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """Formulas 1-3 at offsets from the observer, any shape, peaking at 1 along the head."""
        theta = wrap(np.arctan2(dy, dx) - self.head_angle)
        c_r = min(RADIAL_SPEED_GAIN * self.speed + RADIAL_SPEED_BASE, RADIAL_SPEED_CAP)
        c_a = min(ANGULAR_SPEED_GAIN * self.speed + ANGULAR_SPEED_BASE, ANGULAR_SPEED_CAP)
        return (self._gaussian(c_r, np.hypot(dx, dy), SIGMA_R_M)
                * self._gaussian(c_a, theta, SIGMA_A_RAD) * (np.abs(theta) <= self.half_angle))

    def field_of_view(self) -> np.ndarray:
        """P(the observer resolves this cell), normalised to a maximum of 1. (ny, nx)."""
        fov = self._field_of_view(self.dx, self.dy)
        peak = fov.max()
        return fov / peak if peak > 0 else fov

    def _apparent_width(self, ox: np.ndarray, oy: np.ndarray, facing: np.ndarray) -> np.ndarray:
        """Angle each occluder's torso subtends at the observer (Formula 15), in radians.

        The torso is human_width_m wide across its facing direction and human_depth_m deep along
        it; its apparent width is the larger angle between the lines of sight to opposite corners.
        """
        hw, hd = self.human_width_m / 2.0, self.human_depth_m / 2.0
        local = np.array([[hd, hw], [-hd, hw], [-hd, -hw], [hd, -hw]])
        cos, sin = np.cos(facing), np.sin(facing)
        rot = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], axis=1)
        v = (np.einsum("nij,kj->nki", rot, local)
             + np.stack([ox - self.x, oy - self.y], -1)[:, None, :])                     # (N, 4, 2)
        a, b = v[:, [0, 1]], v[:, [2, 3]]
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        cos_ab = np.sum(a * b, -1) / (norms + 1e-10)
        return np.max(np.arccos(np.clip(cos_ab, -1.0, 1.0)), axis=1)

    def _shadows(self, dx: np.ndarray, dy: np.ndarray, ox: np.ndarray, oy: np.ndarray,
                 facing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each occluder's angular profile at offsets from the observer, peaking at 1 on the line of
        sight through it, and the mask of the offsets behind it. Both (N, *dx.shape)."""
        d_ij = np.hypot(ox - self.x, oy - self.y)
        per_occluder = (slice(None),) + (None,) * np.ndim(dx)
        off_ray = wrap(np.arctan2(dy, dx)[None]
                       - np.arctan2(oy - self.y, ox - self.x)[per_occluder])
        # A near, wide occluder casts a broad shadow, a far, narrow one a thin sliver (Formula 6).
        c_s = d_ij / (self._apparent_width(ox, oy, facing) + 1e-10)
        profile = self._gaussian(c_s[per_occluder], off_ray, OCCLUSION_SIGMA_RAD)

        # The shadow falls only behind the occluder's nearest point: its centre or either shoulder.
        half = self.human_width_m / 2.0
        shoulders = [np.hypot(ox + half * np.cos(facing + s) - self.x,
                              oy + half * np.sin(facing + s) - self.y)
                     for s in (np.pi / 2, -np.pi / 2)]
        near_edge = np.minimum(d_ij, np.minimum(*shoulders))[per_occluder]
        return profile, np.hypot(dx, dy)[None] > near_edge

    def occlusions(self, ox: ArrayLike, oy: ArrayLike, shoulder_angles: ArrayLike) -> np.ndarray:
        """Visibility left after every occluder, in [1 - max_occlusion_alpha, 1]. (ny, nx).

        ox, oy           the other players' positions in metres
        shoulder_angles  the direction each of them faces, radians counter-clockwise from +x
        """
        ox, oy = np.asarray(ox, float), np.asarray(oy, float)
        if len(ox) == 0:
            return np.ones((self.ny, self.nx))
        facing = np.asarray(shoulder_angles, float)
        profile, behind = self._shadows(self.dx, self.dy, ox, oy, facing)
        profile /= np.maximum(profile.max(axis=(1, 2), keepdims=True), 1e-12)
        return np.prod(1.0 - profile * behind * self.max_occlusion_alpha, axis=0)

    def compute(self, ox: ArrayLike, oy: ArrayLike, shoulder_angles: ArrayLike) -> np.ndarray:
        """The vision map: field of view times occlusion. (ny, nx), values in [0, 1]."""
        return self.field_of_view() * self.occlusions(ox, oy, shoulder_angles)

    def _in_elevation(self, dx: np.ndarray, dy: np.ndarray, z: ArrayLike) -> np.ndarray:
        """Whether offsets from the observer at heights `z` over the pitch lie inside the field in
        elevation: seen from the eyes, between VERTICAL_DOWN_DEG under and VERTICAL_UP_DEG over
        where the head points."""
        if self.eye_z is None:
            raise ValueError("a point's height is seen from the eyes: give the observer its eye_z")
        over = np.arctan2(np.asarray(z, float) - self.eye_z, np.hypot(dx, dy)) - self.head_pitch
        return (over <= np.deg2rad(VERTICAL_UP_DEG)) & (over >= -np.deg2rad(VERTICAL_DOWN_DEG))

    def at(self, x: ArrayLike, y: ArrayLike, ox: ArrayLike, oy: ArrayLike,
           shoulder_angles: ArrayLike, z: ArrayLike | None = None) -> np.ndarray:
        """The vision map at points (x, y) in pitch metres, any shape: how visible each point was,
        with every Gaussian at its own peak of 1 and no grid anywhere. With `z`, each point's
        height over the pitch in metres, a point outside the field in elevation is not seen
        (`_in_elevation`), which the plan cannot say of a ball in the air; without it the plan's
        own value."""
        dx, dy = np.asarray(x, float) - self.x, np.asarray(y, float) - self.y
        fov = self._field_of_view(dx, dy)
        if z is not None:
            fov = fov * self._in_elevation(dx, dy, z)
        ox, oy = np.asarray(ox, float), np.asarray(oy, float)
        if len(ox) == 0:
            return fov
        profile, behind = self._shadows(dx, dy, ox, oy, np.asarray(shoulder_angles, float))
        return fov * np.prod(1.0 - profile * behind * self.max_occlusion_alpha, axis=0)

    def sample(self, surface: np.ndarray, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Read a drawn surface at pitch coordinates, at the nearest cell."""
        length, width = self.pitch
        ix = np.clip(((np.asarray(x) + length / 2) / length * (self.nx - 1)).round(), 0,
                     self.nx - 1).astype(int)
        iy = np.clip(((np.asarray(y) + width / 2) / width * (self.ny - 1)).round(), 0,
                     self.ny - 1).astype(int)
        return surface[iy, ix]


def frame_maps(x: ArrayLike, y: ArrayLike, head_angle: ArrayLike, speed: ArrayLike,
               facing: ArrayLike, pitch: tuple[float, float], device: str | None = None,
               **options: float) -> np.ndarray:
    """Every player's vision map in one frame, each seen past all the others: (P, ny, nx).

    x, y, head_angle, speed and facing are (P,), as `Vision` takes them one at a time; `options`
    are `Vision`'s own fields. All P maps are built at once through torch in float32, on the GPU
    when there is one, unless `device` says otherwise ("cpu", "cuda" or "numpy"); without torch,
    which the `avatars` extra brings, map by map through `Vision.compute`. Both give the same maps
    to the tolerance tests/test_vision.py sets; how far apart they fall on real frames, and where,
    docs/research/checks/vision_frame_maps.py measures.
    """
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None or device == "numpy":
        return np.stack([_one_map(i, x, y, head_angle, speed, facing, pitch, options)
                         for i in range(len(np.asarray(x)))])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        return _maps_torch(torch, x, y, head_angle, speed, facing, pitch, device, options)


def _one_map(i: int, x: ArrayLike, y: ArrayLike, head: ArrayLike, speed: ArrayLike,
             facing: ArrayLike, pitch: tuple[float, float], options: dict) -> np.ndarray:
    x, y, facing = (np.asarray(a, float) for a in (x, y, facing))
    others = np.arange(len(x)) != i
    v = Vision(x[i], y[i], float(np.asarray(head)[i]), float(np.asarray(speed)[i]), pitch,
               **options)
    return v.compute(x[others], y[others], facing[others])


def _maps_torch(torch: object, x: ArrayLike, y: ArrayLike, head: ArrayLike, speed: ArrayLike,
                facing: ArrayLike, pitch: tuple[float, float], device: str,
                options: dict) -> np.ndarray:
    """`Vision.compute` for every player at once; the same steps, with observers on axis 0 and
    occluders on axis 1. For P players on an ny by nx grid, distance and bearing are (P, ny, nx),
    each pair's offset (P, P), each torso's corners seen from each observer (P, P, 4, 2) and each
    occluder's angle off the ray to every cell (P, P, ny, nx)."""
    ref = Vision(0.0, 0.0, 0.0, 0.0, pitch, **options)
    x, y, head, speed, facing = (torch.as_tensor(np.asarray(a, np.float32), device=device)
                                 for a in (x, y, head, speed, facing))

    def wrap_(a: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(a), torch.cos(a))

    gx = torch.as_tensor(ref.gx[0].astype(np.float32), device=device)
    gy = torch.as_tensor(ref.gy[:, 0].astype(np.float32), device=device)
    dx, dy = gx[None, None, :] - x[:, None, None], gy[None, :, None] - y[:, None, None]
    dist, bearing = torch.hypot(dx, dy), torch.atan2(dy, dx)

    theta = wrap_(bearing - head[:, None, None])
    c_r = torch.clamp(RADIAL_SPEED_GAIN * speed + RADIAL_SPEED_BASE, max=RADIAL_SPEED_CAP)
    c_a = torch.clamp(ANGULAR_SPEED_GAIN * speed + ANGULAR_SPEED_BASE, max=ANGULAR_SPEED_CAP)
    fov = (torch.exp(-c_r[:, None, None] * (dist / SIGMA_R_M) ** 2)
           * torch.exp(-c_a[:, None, None] * (theta / SIGMA_A_RAD) ** 2)
           * (theta.abs() <= ref.half_angle))
    peak = fov.amax(dim=(1, 2), keepdim=True)
    fov = fov / torch.where(peak > 0, peak, torch.ones_like(peak))

    rx, ry = x[None, :] - x[:, None], y[None, :] - y[:, None]
    d_ij = torch.hypot(rx, ry)
    hw, hd = ref.human_width_m / 2.0, ref.human_depth_m / 2.0
    local = torch.tensor([[hd, hw], [-hd, hw], [-hd, -hw], [hd, -hw]], device=device)
    cos, sin = torch.cos(facing), torch.sin(facing)
    corners = torch.stack([cos[:, None] * local[:, 0] - sin[:, None] * local[:, 1],
                           sin[:, None] * local[:, 0] + cos[:, None] * local[:, 1]], -1)
    v = corners[None] + torch.stack([rx, ry], -1)[:, :, None, :]
    a, b = v[:, :, [0, 1]], v[:, :, [2, 3]]
    cos_ab = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-10)
    apparent = torch.arccos(torch.clamp(cos_ab, -1.0, 1.0)).amax(dim=-1)
    c_s = d_ij / (apparent + 1e-10)

    off_ray = wrap_(bearing[:, None] - torch.atan2(ry, rx)[:, :, None, None])
    profile = torch.exp(-c_s[:, :, None, None] * (off_ray / OCCLUSION_SIGMA_RAD) ** 2)
    profile = profile / torch.clamp(profile.amax(dim=(2, 3), keepdim=True), min=1e-12)
    half = ref.human_width_m / 2.0
    near_edge = d_ij
    for s in (np.pi / 2, -np.pi / 2):
        near_edge = torch.minimum(near_edge, torch.hypot(rx + half * torch.cos(facing + s)[None],
                                                         ry + half * torch.sin(facing + s)[None]))
    behind = dist[:, None] > near_edge[:, :, None, None]
    profile = profile * behind * (~torch.eye(len(x), dtype=torch.bool, device=device))[..., None,
                                                                                         None]
    occlusion = torch.prod(1.0 - profile * ref.max_occlusion_alpha, dim=1)
    return (fov * occlusion).cpu().numpy()
