"""Avatars for the 3D viewer: MHR shaped as one footballer and posed on the pose's joints.

MHR, the Momentum Human Rig (Meta, arXiv 2511.15586; code and assets Apache-2.0), at LOD 1: 127
joints, 18,439 vertices, non-linear pose correctives, and an identity of 45 components, 20 for the
body, 20 for the head and 5 for the hands. Every player wears one identity, IDENTITY: its body
components fitted to the girth profiles of Anny's young athletic man, its head and hands MHR's
mean. Each player's skeleton takes its own proportions (PROPORTIONS) from the fit.

The fit moves MHR's model parameters on every player-frame of a clip at once. Its keypoints are
MHR's joints and, for the nose, ears, toes and heels, a vertex of MHR's mean body carried rigidly
by the joint it sits on. It frees only what the 23 COCO keypoints see (no finger, no hand or eye
scale, no wrist turn or forearm twist), keeps every parameter inside MHR's own limits
(compact_v6_1.model), and calibrates each keypoint's offset to the provider's in two passes.

A clip needs a body for every player on every pose frame, and the pose has one only for the
players the camera resolved. `Avatar.motion` fills the rest: a gap of up to GAP_FRAMES is bridged
by interpolation, as a drawing smooths, and a longer one is estimated. Its body is the one fitted
to the joints a measured body of the same data lends it (`trackviz.strides`), a stride that
matches how the tracking moves it, or, where it is lent none, the clip's typical stance
(`Avatar.stance`) on the tracked point, facing where it is told; slow and near a measured frame
it keeps the posture it was seen in. Either way it is flagged as estimated, so the drawing tells
it apart. `Avatar.give_way` moves an estimated body out of a measured one it would pass through.
The pose's heights over the pitch are noisy by some centimetres either way, so a body's height
comes from what it rests on: `Avatar.ground` puts its lowest boot point on the turf, or the knee
or hip of a body gone to ground, and `Avatar.flight` lifts it off where no boot is in stance,
along the arc gravity gives a flight that long. `Avatar.plant` keeps a foot where it stands,
which the pose's own feet do not.

Three things leave the fit's plain smoothing. Round a kick the legs take a shorter filter, since
the longer one halves the speed of the boot that strikes. A frame whose shoulders or hips the pose
puts far closer than the player's own is no rigid body, so it counts less and leans on the frames
either side of it. And a trunk's turn from one frame to the next is pulled back past what a body
can do (TRUNK_RAD), since a fit left to itself turns some bodies faster than the joints it was
given. The joints also cross a body's legs now and then, a shin or a foot inside the other leg:
those rows alone are fitted once more with spheres along the legs kept apart (`_limbs`,
`_legs_apart`), every other body left to the bit as it was, and the planting holds them apart
as it turns the legs. How far a leg lies under the other's skin is read off the body as drawn
(`Avatar.through`).

What is drawn is what is read: the skinning keeps each vertex's four influences with weights in
steps of 1/255, the rotations travel as their quaternions' smallest three (`quantize`), and the pose
correctives as a PCA basis in float16 with int8 codes for each body (`compress`), all as the viewer
takes them, so the vertices `Avatar.skin` returns are the ones on screen, and the offside line and
the ball's touches are read off them. A boot is its foot's own surface stood off the skin, thicker
under the sole and cut level at its collar; it is skinned like the foot and belongs to the body
Law 11 counts.

Needs the `avatars` extra (mhr and pymomentum, torch through them); MHR's assets are fetched once
from its release (`assets`).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import roma
import torch
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, Delaunay

from . import rotations
from .ball import GRAVITY
from .kinematics import run_starts
from .pose import JOINTS, POSE_FPS
from .strides import BLEND_FRAMES, GAP_FRAMES, WALK_MPS

# pymomentum, which mhr imports, scripts its backends with torch.jit.script, which torch deprecates:
# the warning is theirs and changes nothing here, so it stays out of every import of this module
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script` is deprecated", FutureWarning)
    from mhr.mhr import MHR

MHR_RELEASE = "https://github.com/facebookresearch/MHR/releases/download/v1.0.1/assets.zip"
MHR_SHA256 = "e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94"
LOD = 1
ASSET_FILES = (f"lod{LOD}.fbx", "compact_v6_1.model", f"corrective_blendshapes_lod{LOD}.npz",
               "corrective_activation.npz", "LICENSE.txt")
N_MODEL, N_IDENTITY, N_EXPRESSION = 204, 45, 72
# MHR's 20 body components, fitted by Levenberg-Marquardt to 83 girths, breadths and depths of
# Anny's footballer (torso at nine heights, the limbs at seven points each); the head's 20 and the
# hands' 5 stay at MHR's mean (docs/research/checks/mhr_identity_fit.py).
IDENTITY = (-1.362423, -1.039960, -0.017904, -0.047604, -1.386641, 0.843296, 2.758919, 2.623300,
            3.562611, 3.443638, -0.467650, -0.760505, 0.116170, 0.044909, -0.953247, 1.201517,
            -1.534979, -0.140750, -1.991110, -2.475480)
# MHR's frame (centimetres, y up, facing +z, left +x) to the pitch's (metres, z up, facing -y)
TO_PITCH = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
COCO = {"nose": "nose", "left_eye": "lEye", "right_eye": "rEye", "left_ear": "lEar",
        "right_ear": "rEar", "left_shoulder": "lShoulder", "right_shoulder": "rShoulder",
        "left_elbow": "lElbow", "right_elbow": "rElbow", "left_wrist": "lWrist",
        "right_wrist": "rWrist", "left_hip": "lHip", "right_hip": "rHip", "left_knee": "lKnee",
        "right_knee": "rKnee", "left_ankle": "lAnkle", "right_ankle": "rAnkle",
        "left_big_toe": "lBigToe", "right_big_toe": "rBigToe", "left_small_toe": "lSmallToe",
        "right_small_toe": "rSmallToe", "left_heel": "lHeel", "right_heel": "rHeel"}
# The keypoints that are MHR's joints, and the joint that carries each of the others.
JOINT_OF = {"left_eye": "l_eye", "right_eye": "r_eye", "left_shoulder": "l_uparm",
            "right_shoulder": "r_uparm", "left_elbow": "l_lowarm", "right_elbow": "r_lowarm",
            "left_wrist": "l_wrist", "right_wrist": "r_wrist", "left_hip": "l_upleg",
            "right_hip": "r_upleg", "left_knee": "l_lowleg", "right_knee": "r_lowleg",
            "left_ankle": "l_talocrural", "right_ankle": "r_talocrural"}
CARRIER = {"nose": "c_head", "left_ear": "c_head", "right_ear": "c_head",
           "left_big_toe": "l_ball", "left_small_toe": "l_ball", "left_heel": "l_foot",
           "right_big_toe": "r_ball", "right_small_toe": "r_ball", "right_heel": "r_foot"}
# A motion's slots, in the rig's order: each joint MHR's limits let turn, the root first; then each
# twist chain, a turn about its bone's x axis that the chain's twist joints share in fixed parts.
TURNING = ("root", "l_upleg", "l_lowleg", "l_foot", "l_talocrural", "l_subtalar", "l_ball",
           "r_upleg", "r_lowleg", "r_foot", "r_talocrural", "r_subtalar", "r_ball", "c_spine0",
           "c_spine1", "c_spine2", "c_spine3", "r_clavicle", "r_uparm", "r_lowarm",
           "r_wrist_twist", "r_wrist", "l_clavicle", "l_uparm", "l_lowarm", "l_wrist_twist",
           "l_wrist", "c_neck", "c_head")
TWISTS = ("l_upleg_twist", "r_upleg_twist", "l_lowleg_twist", "r_lowleg_twist", "l_uparm_twist",
          "r_uparm_twist", "l_lowarm_twist", "r_lowarm_twist", "neck_twist")
BONES = TURNING + TWISTS
# The per-player parameters MHR's limits leave free once the hands are held: how long or wide each
# part of the skeleton is.
PROPORTIONS = ("scale_spine_length", "scale_neck_length", "scale_shoulder_width", "scale_uparms",
               "scale_lowarms", "scale_hip_width", "scale_uplegs", "scale_lowlegs",
               "scale_foot_length")
FINGERS = ("pinky", "ring", "middle", "index", "thumb")
# A relaxed hand, each finger joint closed this far (radians, inside MHR's limits).
CURL = {"index1_rz": 0.3, "index2_rz": 0.5, "index3_rz": 0.35, "middle1_rz": 0.3,
        "middle2_rz": 0.5, "middle3_rz": 0.35, "ring1_rz": 0.35, "ring2_rz": 0.55,
        "ring3_rz": 0.35, "pinky1_rz": 0.4, "pinky2_rz": 0.55, "pinky3_rz": 0.35,
        "thumb1_rz": 0.2, "thumb2_rz": 0.3, "thumb3_rz": 0.2}
INFLUENCES, WEIGHT_STEPS = 4, 255
# centred on the joints at 25 fps, since the bodies are drawn and a centred filter has no lag
SG_WINDOW, SG_ORDER = 9, 2
# Within STRIKE_FRAMES of a kick the legs' joints take SG_STRIKE frames instead, fading back over
# STRIKE_FADE: SG_WINDOW halves the striking boot's speed.
SG_STRIKE, STRIKE_FRAMES, STRIKE_FADE = 5, 6, 3
LEGS_SEEN = ("lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe",
             "rBigToe", "lSmallToe", "rSmallToe")
# A frame whose shoulders or hips the pose puts closer than WIDTH_SHARE of the player's own is
# no rigid body: its keypoints count less, down to nothing at no width, and its pull towards the
# frames either side grows up to HELD times. And a turn in space of the pelvis, the chest or a
# clavicle (TRUNK_TURNS) past TRUNK_RAD a frame, 400 degrees a second, is pulled back,
# STEADY_TRUNK times the square of the excess, whatever the keypoints say: a penalty in the fit
# and not a bound on the body drawn, set on the goal clip, where the pose puts a keeper going to
# ground with his shoulders far closer than his own. A cap over the trunk's angles together held
# back the twist of a body that runs
# (docs/research/checks/render3d_motion.deviation-2026-12-06.md), and one that leaves the
# clavicles free lets the shoulders swing on them past a trunk at its cap. The same cap on the
# limbs was measured and left out: it moved a jump of the body from one frame to others
# (docs/research/checks/render3d_motion.deviation-2026-11-20.md).
WIDTH_SHARE, HELD, TRUNK_RAD, STEADY_TRUNK = 0.7, 100.0, 0.28, 1e4
TRUNK_TURNS = ("root", "c_spine3", "l_clavicle", "r_clavicle")
# The fit, in centimetres: a Huber distance, a pull of every parameter towards rest and of each
# frame towards the one before.
HUBER_CM, PRIOR, SMOOTH = 5.0, 1e-3, 1e-3
ITERATIONS, LEARNING_RATE = 600, 0.03
# A body the camera loses while slower than WALK_MPS keeps the posture it was last or next seen in
# for up to HOLD_FRAMES (2 s), fading over the second half to the body it is given there: a
# player down after a challenge stays down rather than standing until the pose finds him again,
# and then falling. GAP_FRAMES, BLEND_FRAMES and WALK_MPS are `trackviz.strides`'s.
HOLD_FRAMES = 50
# A boot is its foot's own surface: its top BOOT_COLLAR_M above the ankle joint, its upper
# BOOT_SKIN_M off the skin, clear of the sock, its sole BOOT_SOLE_M under the foot, and its
# collar's lip BOOT_RIM_M off the skin, under the sock. Set by eye against a football boot.
BOOT_COLLAR_M, BOOT_SKIN_M, BOOT_SOLE_M, BOOT_RIM_M = 0.01, 0.006, 0.012, 0.001
BOOT_UV = (0.2495, 0.985)                  # in a strip of MHR's texture no part of the body uses
CHUNK = 256     # bodies skinned at once: their (CHUNK, V, 3, 4) float32 blend, 12 kB a vertex
LEG_CHUNK = 32  # bodies whose legs are set against each other at once, a distance a vertex pair
# Where `Avatar.through` reads one leg against the other: the knee is the skin within KNEE_M of
# its joint at rest, and a reading under SKIN_M is the mesh's own coarseness.
LEG_BANDS = ("feet", "shins", "knees", "thighs, lowest quarter", "thighs, second quarter",
             "thighs, third quarter", "thighs, top quarter")
KNEE_M, SKIN_M, WIND_CHUNK = 0.08, 0.002, 1024
# Planting the feet (`Avatar.plant`): a sole vertex this high counts e^-1/2 as down, the soft
# contact of Tu et al. 2025, "World-Coordinate Human Motion Retargeting via SAM 3D Body", eq. 7,
# and the bones the correction may turn, as GVHMR's inverse kinematics solves the legs' local
# poses (Shen et al. 2024, section 3.2). The weights were set on the viewer's goal clip against
# its sliding and keypoints.
SOLE_SIGMA_M = 0.015
# A foot on the turf moves far slower than its body, a swinging one faster: a sole vertex counts
# as down only below STANCE_MPS plus STANCE_SHARE of the root's speed, fading over STANCE_FADE_MPS.
STANCE_MPS, STANCE_SHARE, STANCE_FADE_MPS = 0.5, 0.3, 0.25
LEGS = ("l_upleg", "l_lowleg", "l_foot", "l_talocrural", "l_ball", "r_upleg", "r_lowleg",
        "r_foot", "r_talocrural", "r_ball")
PLANT_ITERATIONS, PLANT_RATE = 400, 0.01
SLIDE, PENETRATION, KEEP, STEADY, ROOT_KEEP = 400.0, 400.0, 0.05, 2.0, 2.0
ROOT_CAP_M, TURN_CAP_RAD = 0.10, 0.45    # the most the root may move and a bone turn (26 deg)
STILL_MPS = 1.0
# The legs' spheres (`Avatar._limbs`), which keep one leg out of the other: LIMB_SPHERES to a
# thigh, a shin and a foot, each holding LIMB_COVER per cent of its slice of skin, and LEGS_APART
# what a sphere that enters another costs, a square centimetre in the fit and a square metre in
# the planting, as PENETRATION there. Set on the viewer's goal clip.
LIMB_SPHERES, LIMB_COVER, LEGS_APART = (8, 10, 5), 90, (1.0, 400.0)
# A flight (`Avatar.flight`): up to FLIGHT_FRAMES with no sole point within FLIGHT_SOLE_M of the
# turf slower than a planted foot's limit. A longer stretch with no foot still is a body the
# planting could not hold, and is left on the turf.
FLIGHT_FRAMES, FLIGHT_SOLE_M = 6, 0.02
# The segments that may not pass through another body's, and the farthest two roots can be and
# still touch.
TRUNK = ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "l_clavicle", "r_clavicle",
         "c_neck", "c_head")
REACH_M = 1.0


def assets(folder: str | Path | None = None) -> Path:
    """The folder holding ASSET_FILES: `folder`, else TRACKVIZ_MHR, else
    ~/.cache/trackviz/mhr-1.0.1. What is missing comes out of MHR's release archive, downloaded
    there once (198,943,157 bytes) and checked against MHR_SHA256 before anything is taken from
    it."""
    folder = Path(folder or os.environ.get("TRACKVIZ_MHR",
                                           Path.home() / ".cache" / "trackviz" / "mhr-1.0.1"))
    if all((folder / f).is_file() for f in ASSET_FILES):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "assets.zip"
    if not archive.is_file():
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(MHR_RELEASE, part)
        part.rename(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != MHR_SHA256:
        raise ValueError(f"{archive} is not MHR v1.0.1's release archive: sha256 "
                         f"{digest.hexdigest()}")
    with zipfile.ZipFile(archive) as z:
        members = {Path(m).name: m for m in z.namelist()}
        for f in ASSET_FILES:
            (folder / f).write_bytes(z.read(members[f]))
    return folder


def segment(joint: str) -> str:
    """The body segment a joint of MHR's rig moves: a twist joint its bone's, the wrist's twist the
    forearm's, a finger the hand's (the wrist), the ankle's small joints the foot's, and the
    face's the head's."""
    side = joint[:2] if joint[:2] in ("l_", "r_") else ""
    if joint.endswith("_proc"):
        return joint.split("_twist")[0]
    if joint.endswith("wrist_twist"):
        return f"{side}lowarm"
    if any(f in joint for f in FINGERS):
        return f"{side}wrist"
    if any(k in joint for k in ("talocrural", "subtalar", "transversetarsal")):
        return f"{side}foot"
    if joint.startswith(("c_jaw", "c_teeth", "c_tongue", "l_eye", "r_eye", "c_head")):
        return "c_head"
    return "root" if joint == "body_world" else joint


@dataclass(frozen=True)
class Motion:
    """Bodies on the pitch, one per row.

    rotation     (B, S, 4) each slot of BONES turned from rest, a unit quaternion (x, y, z, w):
                 a joint's in its own frame, the root's on the pitch, a twist chain's about x
    shift        (B, 3) how far the root stands from where it stands at rest, metres
    proportions  (B, P) each of PROPORTIONS, the player's own
    measured     (B,) fitted to the pose, or bridging a gap of up to GAP_FRAMES; else estimated
    correctives  (B, K) the pose correctives' coefficients on the avatar's basis, once compressed
    lift         (B,) how far the body stands over the turf it would rest on (`Avatar.ground`),
                 metres: 0 but in a flight (`Avatar.flight`); None before any is looked for
    """

    rotation: np.ndarray
    shift: np.ndarray
    proportions: np.ndarray
    measured: np.ndarray
    correctives: np.ndarray | None = None
    lift: np.ndarray | None = None

    def __getitem__(self, rows: slice | np.ndarray) -> Motion:
        return Motion(self.rotation[rows], self.shift[rows], self.proportions[rows],
                      self.measured[rows],
                      None if self.correctives is None else self.correctives[rows],
                      None if self.lift is None else self.lift[rows])

    def __len__(self) -> int:
        return len(self.shift)

    def put(self, rows: np.ndarray, part: Motion) -> Motion:
        """This motion with the bodies at `rows` (indices) replaced by `part`'s, row for row, and
        every other body as it was, to the bit."""
        def into(mine: np.ndarray | None, theirs: np.ndarray | None) -> np.ndarray | None:
            if mine is None:
                return None
            out = mine.copy()
            out[rows] = theirs
            return out

        return Motion(*(into(getattr(self, f), getattr(part, f)) for f in
                        ("rotation", "shift", "proportions", "measured", "correctives", "lift")))


@dataclass(frozen=True)
class Avatar:
    """MHR as the footballer, ready to fit, pose and skin; tensors on one device, pitch frame
    (metres, z up, facing -y at rest).

    vertices   (V, 3) the rest mesh at IDENTITY; `faces` (F, 3) its triangles, `uv` (T, 2) and
               `face_uv` (F, 3) its texture coordinates
    names, parent  the rig's 127 joints and each one's parent (-1 for body_world)
    rest       (J, 4, 4) each joint's rest pose
    pre        (J, 3, 3) each joint's rotation from its parent at rest, MHR's pre-rotation
    offset     (J, 3) each joint's place in its parent's frame at rest; `lengths` (P, J, 3) how
               each of PROPORTIONS moves it
    index      (V, 4) and `weight` (V, 4): each vertex's four influences, weights in steps of
               1/255 that sum to one
    boots      the boots' vertices (M, 3) at rest, their triangles (G, 3), the foot vertex each
               one stands out from, and the vertices they stand on, each boot's convex hull
    basis      (K, V, 3) the pose correctives' basis once compressed (`with_correctives`)
    added      for the vertices `split` adds after MHR's own, the two MHR vertices each lies
               between (C, 2) and its share of the way from the first to the second (C,)
    params, lo, hi, free, shared   the 204 model parameters' names, MHR's limits on them, which
               the fit moves, and which are a player's own rather than a frame's
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    uv: torch.Tensor
    face_uv: torch.Tensor
    names: tuple[str, ...]
    parent: tuple[int, ...]
    rest: torch.Tensor
    pre: torch.Tensor
    offset: torch.Tensor
    lengths: torch.Tensor
    index: torch.Tensor
    weight: torch.Tensor
    boots: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    params: tuple[str, ...]
    lo: torch.Tensor
    hi: torch.Tensor
    free: torch.Tensor
    shared: torch.Tensor
    rig: MHR = field(repr=False, compare=False)
    basis: torch.Tensor | None = None
    added: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(cls, device: str | None = None) -> Avatar:
        """MHR at LOD 1 wearing IDENTITY, from `assets()`, on `device` (the GPU if any)."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        rig = MHR.from_files(folder=assets(), device=torch.device(device), lod=LOD)
        ch = rig.character
        names = tuple(ch.skeleton.joint_names)
        parent = tuple(int(p) for p in ch.skeleton.joint_parents)
        params = tuple(ch.parameter_transform.names)[:N_MODEL]
        lo, hi = (np.asarray(x, dtype=np.float64)[:N_MODEL] for x in ch.model_parameter_limits)
        unseen = [any(f in n for f in FINGERS) or n.startswith(("scale_r_hands", "scale_l_hands",
                                                                 "scale_eye"))
                  or n.endswith(("_wrist_ry", "_wrist_rz", "_lowarm_twist")) for n in params]
        free = ~np.array(unseen) & (hi > lo)
        shared = np.array([n.startswith("scale_") or "length_flexible" in n
                           or "width_flexible" in n for n in params])
        if tuple(np.array(params)[free & shared]) != PROPORTIONS:
            raise ValueError("MHR's limits leave other proportions free than PROPORTIONS")
        transform = np.asarray(ch.parameter_transform.transform)[:, :N_MODEL].reshape(
            len(names), 7, N_MODEL)
        lengths = transform[:, :3][..., [params.index(p) for p in PROPORTIONS]]
        to = torch.tensor(TO_PITCH, dtype=torch.float32, device=device)
        f32 = dict(dtype=torch.float32, device=device)

        ident = torch.zeros(1, N_IDENTITY, **f32)
        ident[0, :len(IDENTITY)] = torch.tensor(IDENTITY, **f32)
        with torch.no_grad():
            rest_cm = rig.character_torch.blend_shape.forward(
                torch.cat([ident, torch.zeros(1, N_EXPRESSION, **f32)], 1))[0]
        index = torch.as_tensor(np.asarray(ch.skin_weights.index, dtype=np.int64)[:, :INFLUENCES],
                                device=device)
        weight = torch.as_tensor(np.asarray(ch.skin_weights.weight)[:, :INFLUENCES], **f32)
        weight = _in_steps(weight / weight.sum(1, keepdim=True))
        avatar = cls(vertices=rest_cm @ to / 100, faces=torch.as_tensor(
                         np.asarray(ch.mesh.faces, dtype=np.int64), device=device),
                     uv=torch.as_tensor(np.asarray(ch.mesh.texcoords), **f32),
                     face_uv=torch.as_tensor(np.asarray(ch.mesh.texcoord_faces, dtype=np.int64),
                                             device=device),
                     names=names, parent=parent, rest=torch.empty(0, **f32),
                     pre=roma.unitquat_to_rotmat(torch.as_tensor(
                         np.asarray(ch.skeleton.pre_rotations), **f32)),
                     offset=torch.as_tensor(np.asarray(ch.skeleton.offsets) / 100, **f32),
                     lengths=torch.as_tensor(np.moveaxis(lengths, -1, 0) / 100, **f32),
                     index=index, weight=weight, boots=(torch.empty(0),) * 4, params=params,
                     lo=torch.as_tensor(lo, **f32), hi=torch.as_tensor(hi, **f32),
                     free=torch.as_tensor(free, **f32),
                     shared=torch.as_tensor(shared, device=device), rig=rig)
        still = torch.eye(3, **f32).expand(1, len(BONES), 3, 3)
        rest, _ = avatar._pose(still, torch.zeros(1, 3, **f32),
                               torch.zeros(1, len(PROPORTIONS), **f32), curl=False)
        avatar = replace(avatar, rest=rest[0])
        return replace(avatar, boots=_boots(avatar))

    @property
    def device(self) -> torch.device:
        return self.vertices.device

    def with_correctives(self, basis: torch.Tensor) -> Avatar:
        """This avatar skinning each body with `basis` (K, V, 3), metres on the rest mesh, weighed
        by the motion's `correctives`."""
        return replace(self, basis=torch.as_tensor(basis, dtype=torch.float32, device=self.device))

    def split(self, pair: np.ndarray, share: np.ndarray, faces: np.ndarray, uv: np.ndarray,
              face_uv: np.ndarray) -> Avatar:
        """This avatar with vertices added on its mesh's edges and the mesh triangulated anew: the
        i-th new vertex lies `share[i]` of the way from MHR's vertex `pair[i, 0]` to `pair[i, 1]`
        and skins and corrects as that point of the edge, its weights the edge's blend (the four
        largest, in steps) and its correctives the blend of the two ends'. `faces`, `uv` and
        `face_uv` are the new mesh over MHR's vertices and then the new ones. It comes before
        `with_correctives`, whose basis has a row per vertex."""
        if self.added is not None or self.basis is not None:
            raise ValueError("split an avatar once, before it takes its correctives' basis")
        long = dict(dtype=torch.int64, device=self.device)
        pair = torch.as_tensor(pair, **long)
        share = torch.as_tensor(share, dtype=torch.float32, device=self.device)
        point = torch.lerp(self.vertices[pair[:, 0]], self.vertices[pair[:, 1]], share[:, None])
        blend = torch.lerp(self._dense[pair[:, 0]], self._dense[pair[:, 1]], share[:, None])
        weight, index = blend.topk(INFLUENCES, 1)
        weight = _in_steps(weight / weight.sum(1, keepdim=True))
        return replace(self, vertices=torch.cat([self.vertices, point]),
                       faces=torch.as_tensor(faces, **long),
                       face_uv=torch.as_tensor(face_uv, **long),
                       uv=torch.as_tensor(uv, dtype=torch.float32, device=self.device),
                       index=torch.cat([self.index, index]),
                       weight=torch.cat([self.weight, weight]), added=(pair, share))

    # ── the rig ──────────────────────────────────────────────────────────────────────────────

    @cached_property
    def _rig(self) -> dict[str, torch.Tensor | list]:
        """What composing the rig needs beyond the dataclass: the joints level by level from the
        root, the slot each turning joint takes, each twist joint's chain and share of its angle,
        the fingers' curl, and body_world's pose on the pitch."""
        ch, dev = self.rig.character, self.device
        depth = np.zeros(len(self.names), int)
        for j, p in enumerate(self.parent):
            depth[j] = depth[p] + 1 if p >= 0 else 0
        levels = [torch.tensor(np.flatnonzero(depth == d), device=dev)
                  for d in range(2, depth.max() + 1)]
        transform = np.asarray(ch.parameter_transform.transform)
        twist, share = [], []
        for j, name in enumerate(self.names):
            if name.endswith("_proc"):
                col = np.flatnonzero(np.abs(transform[7 * j + 3]) > 0)
                chain = self.params[col[0]] if len(col) else TWISTS[0]
                twist.append((j, BONES.index(chain)))
                share.append(float(transform[7 * j + 3, col[0]]) if len(col) else 0.0)
        curl = np.zeros(N_MODEL + N_IDENTITY + N_EXPRESSION)
        for s in "lr":
            for k, v in CURL.items():
                curl[self.params.index(f"{s}_{k}")] = v
        joint_p = curl @ transform.T
        euler = torch.as_tensor(joint_p.reshape(len(self.names), 7)[:, 3:6], dtype=torch.float32,
                                device=dev)
        fingers = [j for j, n in enumerate(self.names) if any(f in n for f in FINGERS)]
        to = torch.tensor(TO_PITCH.T, dtype=torch.float32, device=dev)
        world = torch.eye(4, device=dev)
        world[:3, :3] = to @ self.pre[0]
        world[:3, 3] = to @ self.offset[0]
        root = torch.eye(4, device=dev)
        root[:3, :3] = world[:3, :3] @ self.pre[1]
        root[:3, 3] = world[:3, :3] @ self.offset[1] + world[:3, 3]
        return {"levels": levels, "slot": torch.tensor([self.names.index(b) for b in TURNING],
                                                       device=dev),
                "parent": torch.tensor(self.parent, device=dev),
                "twist": torch.tensor(twist, device=dev).reshape(-1, 2),
                "share": torch.tensor(share, device=dev),
                "fingers": torch.tensor(fingers, device=dev), "curl": _euler(euler[fingers]),
                "curl_params": torch.as_tensor(curl[:N_MODEL], dtype=torch.float32, device=dev),
                "body_world": world, "root_rest": root}

    def _pose(self, rot: torch.Tensor, shift: torch.Tensor, proportions: torch.Tensor,
              curl: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, J, 4, 4) every joint's pose on the pitch and (B, J, 3, 3) its turn from rest, from
        the slots' turns `rot` (B, S, 3, 3), the root's shift and the proportions, composed as
        Momentum composes them: a joint's place is its offset plus what the proportions add, its
        turn its pre-rotation times the slot's turn, both in its parent's frame. The fingers take
        CURL unless `curl` is False, as at rest, where the mesh has them straight."""
        r, b = self._rig, len(rot)
        turn = torch.eye(3, device=self.device).repeat(b, len(self.names), 1, 1)
        turn[:, r["slot"]] = rot[:, :len(TURNING)]
        chain = rot[:, r["twist"][:, 1]]
        angle = torch.atan2(chain[..., 2, 1], chain[..., 1, 1]) * r["share"]
        turn[:, r["twist"][:, 0]] = _rx(angle)
        if curl:
            turn[:, r["fingers"]] = r["curl"]
        local = torch.eye(4, device=self.device).repeat(b, len(self.names), 1, 1)
        local[..., :3, :3] = self.pre @ turn
        local[..., :3, 3] = self.offset + torch.einsum("bp,pjn->bjn", proportions, self.lengths)
        world = torch.empty_like(local)
        world[:, 0] = r["body_world"]
        world[:, 1] = r["root_rest"]
        world[:, 1, :3, :3] = rot[:, 0] @ r["root_rest"][:3, :3]
        world[:, 1, :3, 3] = r["root_rest"][:3, 3] + shift
        for joints in r["levels"]:
            world[:, joints] = world[:, r["parent"][joints]] @ local[:, joints]
        return world, turn

    def forward(self, motion: Motion) -> torch.Tensor:
        """(B, J, 4, 4) every joint's pose on the pitch. A three.js bone given its local part
        (offset, pre-rotation times the slot's turn), and the inverse of its rest pose as bone
        inverse, skins as `skin` does."""
        q = torch.as_tensor(motion.rotation, dtype=torch.float32, device=self.device)
        shift, prop = (torch.as_tensor(x, dtype=torch.float32, device=self.device)
                       for x in (motion.shift, motion.proportions))
        return self._pose(roma.unitquat_to_rotmat(q), shift, prop)[0]

    def correctives(self, motion: Motion) -> torch.Tensor:
        """(B, V, 3) MHR's pose correctives in metres on the rest mesh, exact: its network on each
        joint's turn from rest below the root, as 6D features (mhr.utils.batch6DFromXYZ). A vertex
        `split` added takes the blend of its edge's two ends."""
        net = self.rig.pose_correctives_model.pose_dirs_predictor
        out = []
        with torch.no_grad():
            for i in range(0, len(motion), CHUNK):
                m = motion[i:i + CHUNK]
                q = torch.as_tensor(m.rotation, dtype=torch.float32, device=self.device)
                _, turn = self._pose(roma.unitquat_to_rotmat(q),
                                     *(torch.as_tensor(x, dtype=torch.float32, device=self.device)
                                       for x in (m.shift, m.proportions)))
                six = torch.cat([turn[:, 2:, :, 0], turn[:, 2:, :, 1]], -1)
                six[..., 0] -= 1
                six[..., 4] -= 1
                off = net(six.flatten(1)).reshape(len(q), -1, 3)
                if self.added is not None:
                    pair, share = self.added
                    off = torch.cat([off, torch.lerp(off[:, pair[:, 0]], off[:, pair[:, 1]],
                                                     share[None, :, None])], 1)
                out.append(off @ torch.tensor(TO_PITCH, dtype=off.dtype, device=self.device) / 100)
        return torch.cat(out)

    def coded(self, motion: Motion, basis: np.ndarray, by: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
        """Each body's exact pose correctives on `basis` (K, V, 3, float16) as `encode` codes
        them, taken CHUNK bodies at a time, so a window of any length stays inside the card's
        memory: int8 codes (B, K) and a scale per component (K,) read off the bodies `by` (B,)
        flags, every body by default; a body beyond that scale is held at its code of 127."""
        b = torch.as_tensor(basis, device=self.device).double().reshape(len(basis), -1)
        coef = torch.cat([self.correctives(motion[i:i + CHUNK]).reshape(-1, b.shape[1]).double()
                          @ b.T for i in range(0, len(motion), CHUNK)])
        return quantise(coef, by)

    @cached_property
    def _dense(self) -> torch.Tensor:
        """(V, J) every vertex's weights, the rounded four, as one matrix: skinning is one GEMM."""
        return torch.zeros(len(self.vertices), len(self.names), device=self.device).scatter_(
            1, self.index, self.weight)

    @cached_property
    def _unbind(self) -> torch.Tensor:
        return torch.linalg.inv(self.rest)

    def skin(self, motion: Motion, boots: bool = False) -> torch.Tensor:
        """(B, V, 3) the body's vertices on the pitch, or the boots' (B, M, 3): the rest mesh plus
        the motion's pose correctives on the basis, if both are set, skinned linearly."""
        vertices, dense = self.vertices, self._dense
        basis = self.basis
        if boots:
            vertices, _, source, _ = self.boots
            dense = dense[source]
            basis = None if basis is None else basis[:, source]
        out = []
        for i in range(0, len(motion), CHUNK):
            m = motion[i:i + CHUNK]
            rest = vertices[None]
            if basis is not None and m.correctives is not None:
                coef = torch.as_tensor(m.correctives, dtype=torch.float32, device=self.device)
                rest = rest + torch.einsum("bk,kvn->bvn", coef, basis)
            out.append(_lbs(self.forward(m) @ self._unbind, rest, dense))
        return torch.cat(out)

    def counted(self) -> torch.Tensor:
        """(V,) True for the body Law 11 counts: every part but the arms and hands. The arm starts
        at the bottom of the armpit, the lowest point where the upper arm's skin meets the torso's,
        so the shoulder above that line counts."""
        part = np.array([segment(n) for n in self.names])[self.index[:, 0].cpu().numpy()]
        arm = np.isin(part, [f"{s}_{b}" for s in "lr" for b in ("uparm", "lowarm", "wrist")])
        keep = torch.as_tensor(~arm, device=self.device)
        edges = torch.cat([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        for s in "lr":
            upper = torch.as_tensor(part == f"{s}_uparm", device=self.device)
            torso = torch.as_tensor(np.isin(part, ["c_spine2", "c_spine3", f"{s}_clavicle"]),
                                    device=self.device)
            meet = edges[upper[edges[:, 0]] & torso[edges[:, 1]], 0]
            armpit = self.vertices[meet[self.vertices[meet, 2].argmin()]]
            shoulder = self.rest[self.names.index(f"{s}_uparm"), :3, 3]
            axis = self.rest[self.names.index(f"{s}_lowarm"), :3, 3] - shoulder
            along = (self.vertices - shoulder) @ axis
            keep |= upper & (along < (armpit - shoulder) @ axis)
        return keep

    @cached_property
    def _legs(self) -> list[tuple[torch.Tensor, ...]]:
        """Each leg's skin, the left one first: its vertices (thigh, shin and foot), its
        triangles over them, which of them lie on its open edge, at the hip, and the band of
        LEG_BANDS each lies in at rest: the foot, the shin, the knee within KNEE_M of its joint,
        and the thigh above it in four equal parts up to the hip."""
        part = np.array([segment(n) for n in self.names])[self.index[:, 0].cpu().numpy()]
        faces, out = self.faces.cpu().numpy(), []
        for s in "lr":
            mine = np.isin(part, [f"{s}_{b}" for b in ("upleg", "lowleg", "foot", "ball")])
            used, tri = np.unique(faces[mine[faces].all(1)], return_inverse=True)
            tri = tri.reshape(-1, 3)
            edge, times = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]],
                                            1), axis=0, return_counts=True)
            rim = np.zeros(len(used), bool)
            rim[edge[times == 1].ravel()] = True
            hip, knee = (self.rest[self.names.index(f"{s}_{b}"), 2, 3].item()
                         for b in ("upleg", "lowleg"))
            z = self.vertices[used, 2].cpu().numpy()
            quarter = np.clip((z - knee - KNEE_M) // ((hip - knee - KNEE_M) / 4), 0, 3)
            band = np.where(np.isin(part[used], [f"{s}_foot", f"{s}_ball"]), 0,
                            np.where(z < knee - KNEE_M, 1, np.where(z <= knee + KNEE_M, 2,
                                                                    3 + quarter))).astype(int)
            out.append(tuple(torch.as_tensor(a, device=self.device)
                             for a in (used, tri, rim, band)))
        return out

    @cached_property
    def _limbs(self) -> dict[str, torch.Tensor]:
        """The legs as spheres, which keep one out of the other in the fit and the planting.
        Each thigh, shin and foot is cut across its length into LIMB_SPHERES slices of its skin
        at rest, the thigh and the shin along their bone and the foot along its longest way; a
        slice gives a sphere at its centroid, wide enough to hold LIMB_COVER per cent of its
        vertices across the limb, carried rigidly by the joint that weighs most on it.
        `carrier` (S,), `local` (S, 3) each centre in its carrier's own frame and `radius`
        (S,), metres, and `pairs` (Q, 2): each sphere of a shin or a foot with each of the
        other leg, the parts whose crossing is seen. The thighs press on one another at every
        stride and are left out."""
        part = np.array([segment(n) for n in self.names])[self.index[:, 0].cpu().numpy()]
        v, dense = self.vertices.cpu().numpy().astype(float), self._dense.cpu().numpy()
        rest, unbind = self.rest.cpu().numpy(), self._unbind.cpu().numpy().astype(float)
        carrier, local, radius, leg, low = [], [], [], [], []
        for side, s in enumerate("lr"):
            for names, ends, count in zip(((f"{s}_upleg",), (f"{s}_lowleg",),
                                           (f"{s}_foot", f"{s}_ball")),
                                          (("upleg", "lowleg"), ("lowleg", "talocrural"), None),
                                          LIMB_SPHERES):
                rows = np.flatnonzero(np.isin(part, names))
                if ends is None:
                    axis = np.linalg.svd(v[rows] - v[rows].mean(0), full_matrices=False)[2][0]
                else:
                    a, b = (rest[self.names.index(f"{s}_{e}"), :3, 3] for e in ends)
                    axis = (b - a) / np.linalg.norm(b - a)
                along = v[rows] @ axis
                edges = np.linspace(along.min(), along.max(), count + 1)
                which = np.clip(np.searchsorted(edges, along, side="right") - 1, 0, count - 1)
                for k in range(count):
                    mine = rows[which == k]
                    centre = v[mine].mean(0)
                    off = v[mine] - centre
                    j = int(dense[mine].sum(0).argmax())
                    carrier.append(j)
                    local.append(unbind[j, :3, :3] @ centre + unbind[j, :3, 3])
                    radius.append(np.percentile(np.linalg.norm(
                        off - np.outer(off @ axis, axis), axis=1), LIMB_COVER))
                    leg.append(side)
                    low.append(ends is None or ends[0] == "lowleg")
        leg, low = np.array(leg), np.array(low)
        i, j = np.nonzero(low[:, None] & (leg[:, None] != leg[None]))
        once = ~(low[j] & (i > j))                # a shin against a shin is one pair, not two
        return {"carrier": torch.as_tensor(np.array(carrier), device=self.device),
                "local": torch.as_tensor(np.array(local), dtype=torch.float32,
                                         device=self.device),
                "radius": torch.as_tensor(np.array(radius), dtype=torch.float32,
                                          device=self.device),
                "pairs": torch.as_tensor(np.c_[i, j][once], device=self.device)}

    def _entered(self, centres: torch.Tensor, unit: float = 1.0) -> torch.Tensor:
        """(B,) per body, the squares of how far the spheres of `_limbs` that may not meet
        enter one another, summed, from their centres (B, S, 3) in `unit` to the metre. The
        spheres are SMPLify's proxy of a body part (Bogo et al. 2016, sections 3.1 and 3.2); its
        penalty is a Gaussian of the distance between two centres, which also pushes apart legs
        that do not touch, and this one is a hinge, nothing until they meet."""
        a, b = self._limbs["pairs"].T
        gap = ((centres[:, a] - centres[:, b]).square().sum(-1) + 1e-12).sqrt()
        reach = unit * (self._limbs["radius"][a] + self._limbs["radius"][b])
        return torch.relu(reach - gap).square().sum(-1)

    def through(self, motion: Motion) -> np.ndarray:
        """(B, 7) how far each body's legs pass through one another, metres, read on the skin
        as drawn: per band of LEG_BANDS, the deepest a vertex of that band of one leg lies
        under the surface of the other leg. A crossing that is seen is of the feet, the shins
        or the knees; up the thigh the inside of one presses on the other at every stride. A
        vertex lies under the other leg's surface where it is behind the nearest vertex of it,
        along that vertex's own normal, by more than SKIN_M, and that leg's skin winds round it
        (`_winding`); its depth is how far behind. The winding is what tells a leg inside the
        other from a normal turned over, where the skin of a knee folded to the full passes
        through itself. Nearest a vertex of the leg's open edge, at the hip, a vertex is beyond
        the leg and reads nothing. Legs apart, or that only touch, read 0."""
        depth = []
        with torch.no_grad():
            for i in range(0, len(motion), LEG_CHUNK):
                skin, legs = self.skin(motion[i:i + LEG_CHUNK]), []
                for used, tri, rim, band in self._legs:
                    v = skin[:, used]
                    face = torch.cross(v[:, tri[:, 1]] - v[:, tri[:, 0]],
                                       v[:, tri[:, 2]] - v[:, tri[:, 0]], dim=-1)
                    normal = torch.zeros_like(v)
                    for corner in range(3):
                        normal.index_add_(1, tri[:, corner], face)
                    legs.append((v, torch.nn.functional.normalize(normal, dim=-1), rim, band))
                worst = skin.new_zeros(len(skin), len(LEG_BANDS))
                row = torch.arange(len(skin), device=self.device)[:, None]
                for (mine, _, _, band), (other, normal, rim, _), (_, tri, _, _) in zip(
                        legs, legs[::-1], self._legs[::-1]):
                    near = torch.cdist(mine, other).argmin(-1)                  # (B, A)
                    under = ((other[row, near] - mine) * normal[row, near]).sum(-1)
                    body, vertex = torch.nonzero(under.masked_fill(rim[near], 0) > SKIN_M,
                                                 as_tuple=True)
                    inside = _winding(mine[body, vertex], other, tri, body) > 0.5
                    kept = torch.zeros_like(under)
                    kept[body[inside], vertex[inside]] = under[body[inside], vertex[inside]]
                    worst.scatter_reduce_(1, band.expand(len(skin), -1), kept, "amax")
                depth.append(worst)
        return torch.cat(depth).cpu().numpy()

    # ── the fit ──────────────────────────────────────────────────────────────────────────────

    @cached_property
    def _keypoint_model(self) -> dict[str, torch.Tensor]:
        """Which joint each keypoint is, or carries it, and where a carried one sits in its
        carrier's frame (centimetres, MHR's frame), picked on MHR's mean body at rest."""
        dev = self.device
        with torch.no_grad():
            mean, skel = self.rig(torch.zeros(1, N_IDENTITY, device=dev),
                                  torch.zeros(1, N_MODEL, device=dev), None)
        mark = _landmarks(mean[0].cpu().numpy())
        carrier = [self.names.index(JOINT_OF.get(c) or CARRIER[c]) for c in COCO]
        point = torch.stack([mean[0, mark[c]] if c in mark else skel[0, carrier[k], :3]
                             for k, c in enumerate(COCO)])
        q = skel[0, carrier, 3:7]
        local = _qapply(torch.cat([-q[:, :3], q[:, 3:]], -1), point - skel[0, carrier, :3])
        return {"carrier": torch.tensor(carrier, device=dev),
                "local": local / skel[0, carrier, 7:8],
                "is_joint": torch.tensor([c in JOINT_OF for c in COCO], device=dev)}

    def _curled(self, params: torch.Tensor) -> torch.Tensor:
        """`params` with the fingers in CURL, as the avatar draws them; the fit holds them at 0."""
        return params + self._rig["curl_params"]

    def _joint_parameters(self, params: torch.Tensor) -> torch.Tensor:
        """(B, J * 7) MHR's joint parameters for model parameters `params` (B, 204), the fingers
        curled."""
        pad = torch.zeros(len(params), N_IDENTITY + N_EXPRESSION, device=self.device)
        return self.rig.character_torch.model_parameters_to_joint_parameters(
            torch.cat([self._curled(params), pad], 1))

    def _skeleton_cm(self, params: torch.Tensor) -> torch.Tensor:
        """(B, J, 8) pymomentum's skeleton state in MHR's frame: place (cm), turn (x, y, z, w) and
        scale of every joint."""
        return self.rig.character_torch.joint_parameters_to_skeleton_state(
            self._joint_parameters(params))

    def _keypoints_cm(self, skel: torch.Tensor, offsets: torch.Tensor | None = None
                      ) -> torch.Tensor:
        k = self._keypoint_model
        q, s = skel[:, k["carrier"], 3:7], skel[:, k["carrier"], 7:8]
        at = skel[:, k["carrier"], :3] + _qapply(q, k["local"][None].expand(len(skel), -1, -1)) * s
        kp = torch.where(k["is_joint"][None, :, None], skel[:, k["carrier"], :3], at)
        if offsets is not None:
            kp = kp + _qapply(q, offsets[None].expand(len(skel), -1, -1)) * s
        return kp

    def _optimise(self, target: torch.Tensor, weight: torch.Tensor, seen: torch.Tensor,
                  pid: torch.Tensor, n_players: int, after: torch.Tensor, before: torch.Tensor,
                  held: torch.Tensor, iterations: int, offsets: torch.Tensor | None,
                  given: tuple[torch.Tensor, torch.Tensor] | None = None, apart: bool = False
                  ) -> torch.Tensor:
        """(B, 204) the model parameters closest to `target` (B, 23, 3), centimetres in MHR's frame:
        Huber over the keypoints weighted by `weight`, the pulls to rest and to the frame before,
        that one `held` times as strong for each pair of frames, the turn in space of each joint
        of TRUNK_TURNS between two frames kept under TRUNK_RAD, the player's own parameters shared
        across his rows, all projected into MHR's limits. `given`, parameters (B, 204) and the
        rows (B,) they are fixed on, holds those rows and their players' own parameters where
        they are: the other rows are fitted round them. With `apart` those other rows start
        from where `given` has them, every player's own parameters are held, and a sphere of
        one leg's shin or foot that enters one of the other leg costs LEGS_APART times the
        square of how far (`_limbs`): the pass that takes one leg out of the other
        (`_legs_apart`)."""
        dev, b = self.device, len(target)
        name = {n: i for i, n in enumerate(self.params)}
        trunk = torch.tensor([self.names.index(j) for j in TRUNK_TURNS], device=dev)
        per = torch.zeros(b, N_MODEL, device=dev)
        with torch.no_grad():
            rest = self._skeleton_cm(torch.zeros(1, N_MODEL, device=dev))[0]
        hips = (target[:, 11] + target[:, 12]) / 2
        rest_hips = (rest[self.names.index("l_upleg"), :3]
                     + rest[self.names.index("r_upleg"), :3]) / 2
        lr = target[:, 11] - target[:, 12]
        for axis, i in zip("xyz", range(3)):
            per[:, name[f"root_t{axis}"]] = (hips[:, i] - rest_hips[i]) / 10   # 10 cm a unit
        per[:, name["root_ry"]] = torch.atan2(-lr[:, 2], lr[:, 0])
        own = torch.zeros(n_players, N_MODEL, device=dev)
        if given is not None:
            values, fixed = given
            known = torch.zeros(n_players, dtype=torch.bool, device=dev)
            known[pid[fixed]] = True
            theirs = torch.zeros_like(own)
            theirs[pid[fixed]] = values[fixed]
            if apart:
                known[:], theirs[pid], per = True, values, values.clone()
            per[fixed], own[known] = values[fixed], theirs[known]
        opt = torch.optim.Adam([per.requires_grad_(True), own.requires_grad_(True)],
                               lr=LEARNING_RATE)
        lo, hi = self.lo.clamp(min=-1e6), self.hi.clamp(max=1e6)

        def params() -> torch.Tensor:
            return torch.where(self.shared, own[pid], per) * self.free

        for _ in range(iterations):
            opt.zero_grad()
            skel = self._skeleton_cm(params())
            r = (self._keypoints_cm(skel, offsets) - target).norm(dim=-1)
            huber = torch.nn.functional.huber_loss(r, torch.zeros_like(r), delta=HUBER_CM,
                                                   reduction="none")
            loss = torch.where(seen, huber * weight, 0).sum() / torch.where(seen, weight, 0).sum()
            loss = loss + PRIOR * (per[:, 6:].square().sum(-1).mean() + own.square().sum(-1).mean())
            if apart:
                loss = loss + LEGS_APART[0] * self._entered(self._limb_centres(skel), 100.0).mean()
            if len(after):
                step = per[after] - per[before]
                loss = loss + SMOOTH * (held * step[:, 3:].square().sum(-1)).mean()
                # each trunk joint's turn in space between the two frames, by the chord
                q = skel[:, trunk, 3:7]
                chord = torch.minimum((q[after] - q[before]).square().sum(-1),
                                      (q[after] + q[before]).square().sum(-1)).add(1e-12).sqrt()
                turn = 4 * torch.asin((chord / 2).clamp(max=1 - 1e-6))
                loss = loss + STEADY_TRUNK * torch.relu(turn - TRUNK_RAD).square().mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                per.copy_(torch.maximum(torch.minimum(per, hi), lo))
                own.copy_(torch.maximum(torch.minimum(own, hi), lo))
                if given is not None:
                    per[fixed], own[known] = values[fixed], theirs[known]
        return params().detach()

    def fit_parameters(self, joints: np.ndarray, player: np.ndarray, frame: np.ndarray,
                       err: np.ndarray | None = None, iterations: int = ITERATIONS,
                       kicks: list[tuple[int, int]] | None = None,
                       lent: np.ndarray | None = None) -> tuple[torch.Tensor, np.ndarray]:
        """MHR's model parameters (B, 204) for each row of `joints`, (B, 29, 3) in pose.JOINTS order
        and pitch metres, and each keypoint's residual to the provider's joint in metres, NaN where
        it is missing.

        `player` and `frame` name each row's player and pose frame; `err`, (B, 29) in metres, is
        the provider's own uncertainty of each joint (the pose's p90_mae_cm). The joints are
        smoothed along each run of consecutive frames of a player (centred Savitzky-Golay,
        SG_WINDOW and SG_ORDER); a player keeps one set of PROPORTIONS; a pose is held near the
        one a frame before. The loss is a Huber distance from each keypoint to its joint, weighted
        by the inverse square of that joint's uncertainty against its median over the rows (the
        maximum-likelihood weight for an error that scales with it, so a frame the provider marks
        unsure leans on the frames around it), a small pull of every parameter towards rest and
        that smoothness, every parameter inside MHR's limits. A second pass adds to each keypoint
        its median offset to the provider's joints in its carrier's frame, so a keypoint MHR places
        a little apart from the provider's (an ear, a heel) is not pulled at.

        `kicks`, each a (player, frame), keeps the legs sharp round a kick (`strikes`): a shorter
        filter, and their keypoints at full weight however unsure the provider marks them. A row
        that is no rigid body (`rigid`) weighs its square less and is held to its neighbours up
        to HELD times harder, and the pelvis, the chest and the clavicles (TRUNK_TURNS) turn in
        space at most TRUNK_RAD between two frames, so neither a pose the provider could not
        resolve nor a second pose that fits the same joints throws the body about.

        `lent` (B,) flags the rows whose joints a measured body lends (`trackviz.strides`). The
        other rows are then fitted first and alone, so no measured row's fit depends on a lent one;
        the lent rows after them, over their own players' rows alone, with those players'
        measured rows, proportions and the keypoints' offsets held as that first fit left them,
        each lent row smoothed with, and held near, the rows either side of it as any row is.
        """
        if lent is None or not lent.any():
            return self._fit(joints, player, frame, err, iterations, kicks)[:2]
        own = ~lent
        first, residual, offsets = self._fit(joints[own], player[own], frame[own],
                                             None if err is None else err[own], iterations, kicks)
        params = torch.zeros(len(joints), N_MODEL, device=self.device)
        params[torch.as_tensor(own, device=self.device)] = first
        out = np.full((len(joints), residual.shape[1]), np.nan)
        out[own] = residual
        theirs = np.isin(player, player[lent])
        fixed = torch.as_tensor(own[theirs], device=self.device)
        second, rest, _ = self._fit(joints[theirs], player[theirs], frame[theirs],
                                    None if err is None else err[theirs], iterations, kicks,
                                    (params[torch.as_tensor(theirs, device=self.device)], fixed,
                                     offsets))
        params[torch.as_tensor(lent, device=self.device)] = second[~fixed]
        out[lent] = rest[~own[theirs]]
        return params, out

    def _fit(self, joints: np.ndarray, player: np.ndarray, frame: np.ndarray,
             err: np.ndarray | None, iterations: int, kicks: list[tuple[int, int]] | None,
             given: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
             ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        """`fit_parameters` on its rows, and the keypoints' offsets it calibrated; or, with `given`
        (parameters, the rows they are fixed on, and the offsets), the other rows fitted round
        those in one pass."""
        dev = self.device
        order = np.lexsort((frame, player))
        smoothed = np.empty_like(joints, dtype=float)
        sharp = strikes(frame, player, kicks or [])
        smoothed[order] = smooth(joints[order], frame[order], player[order], sharp[order])
        whole = rigid(joints, player)
        cols = [JOINTS.index(j) for j in COCO.values()]
        to_mhr = 100 * TO_PITCH.T
        raw = torch.tensor(joints[:, cols] @ to_mhr, dtype=torch.float32, device=dev)
        target = torch.tensor(smoothed[:, cols] @ to_mhr, dtype=torch.float32, device=dev)
        seen = torch.isfinite(target).all(-1)
        target = torch.nan_to_num(target)
        weight = torch.ones(seen.shape, device=dev)
        if err is not None:
            e = err[:, cols].astype(float)
            e = np.where(np.isfinite(e) & (e > 0), e, np.nan)
            weight = torch.tensor(np.nan_to_num((np.nanmedian(e) / e) ** 2, nan=1.0),
                                  dtype=torch.float32, device=dev)
        # a leg that kicks is fast and blurred, and the provider marks it unsure for it
        legs = [i for i, j in enumerate(COCO.values()) if j in LEGS_SEEN]
        weight[:, legs] = torch.maximum(weight[:, legs], torch.tensor(
            sharp, dtype=torch.float32, device=dev)[:, None])
        weight = weight * torch.tensor(whole ** 2, dtype=torch.float32, device=dev)[:, None]
        players, pid = np.unique(player, return_inverse=True)
        a, b = order[1:], order[:-1]
        chained = (pid[a] == pid[b]) & (frame[a] == frame[b] + 1)
        pid = torch.tensor(pid, device=dev)
        after, before = (torch.tensor(x[chained], device=dev) for x in (a, b))
        held = torch.tensor(1 + HELD * (1 - np.minimum(whole[a], whole[b])[chained]),
                            dtype=torch.float32, device=dev)
        problem = (target, weight, seen, pid, len(players), after, before, held, iterations)
        if given is None:
            first = self._optimise(*problem, None)
            with torch.no_grad():
                skel = self._skeleton_cm(first)
                carrier = self._keypoint_model["carrier"]
                q, s = skel[:, carrier, 3:7], skel[:, carrier, 7:8]
                local = _qapply(torch.cat([-q[..., :3], q[..., 3:]], -1),
                                raw - self._keypoints_cm(skel)) / s
                local = torch.where((seen & torch.isfinite(raw).all(-1))[..., None], local,
                                    torch.nan)
                offsets = torch.nanmedian(local, 0).values.nan_to_num()
            params = self._optimise(*problem, offsets)
        else:
            offsets = given[2]
            params = self._optimise(*problem, offsets, given[:2])
        params = self._legs_apart(problem, offsets, params, None if given is None else given[1])
        with torch.no_grad():
            residual = (self._keypoints_cm(self._skeleton_cm(params), offsets) - raw).norm(dim=-1)
        return params, residual.cpu().numpy() / 100, offsets

    def _limb_centres(self, skel: torch.Tensor) -> torch.Tensor:
        """(B, S, 3) the centres of the legs' spheres (`_limbs`) on pymomentum's skeleton state
        `skel` (B, J, 8), centimetres in MHR's frame."""
        carrier = self._limbs["carrier"]
        local = (100 * self._limbs["local"])[None].expand(len(skel), -1, -1)
        return skel[:, carrier, :3] + _qapply(skel[:, carrier, 3:7], local) * skel[:, carrier, 7:8]

    def _legs_apart(self, problem: tuple, offsets: torch.Tensor, params: torch.Tensor,
                    fixed: torch.Tensor | None) -> torch.Tensor:
        """`params` (B, 204) with the rows where one leg enters the other fitted once more, for
        half the fit's iterations: from where they are, the legs' spheres kept apart (`_limbs`,
        LEGS_APART), and with every other row, the rows `fixed` flags and each player's own
        parameters held. A body whose legs are apart comes out of it to the bit as it went in,
        so the pass changes the frames a leg is seen through the other on and no other; fitted
        with the spheres from the start, every body of a player moved with his proportions."""
        with torch.no_grad():
            entered = self._entered(self._limb_centres(self._skeleton_cm(params)), 100.0) > 0
        if fixed is not None:
            entered &= ~fixed
        if not entered.any():
            return params
        *rest, iterations = problem
        return self._optimise(*rest, max(iterations // 2, 1), offsets, (params, ~entered),
                              apart=True)

    def fit(self, joints: np.ndarray, player: np.ndarray, frame: np.ndarray,
            err: np.ndarray | None = None, iterations: int = ITERATIONS,
            kicks: list[tuple[int, int]] | None = None, lent: np.ndarray | None = None
            ) -> tuple[Motion, np.ndarray]:
        """A body for each row of `joints`, as `fit_parameters` fits it, and each keypoint's
        residual in metres: all measured, but the rows `lent` flags, which are estimated."""
        params, residual = self.fit_parameters(joints, player, frame, err, iterations, kicks,
                                               lent)
        motion = self._motion(params)
        return (motion if lent is None else replace(motion, measured=~lent)), residual

    def _motion(self, params: torch.Tensor) -> Motion:
        """The motion MHR's model parameters (B, 204) pose: each turning joint's Euler turn, the
        root's on the pitch, each twist chain's angle, the root's shift and the proportions."""
        with torch.no_grad():
            jp = self._joint_parameters(params).reshape(len(params), len(self.names), 7)
            turn = _euler(jp[:, self._rig["slot"], 3:6])
            rest = self._rig["root_rest"][:3, :3]
            root = rest @ turn[:, 0] @ rest.T
            twist = _rx(params[:, [self.params.index(t) for t in TWISTS]])
            rot = torch.cat([root[:, None], turn[:, 1:], twist], 1)
            shift = jp[:, 1, :3] @ self._rig["body_world"][:3, :3].T / 100
        return Motion(roma.rotmat_to_unitquat(rot).cpu().numpy().astype(float),
                      shift.cpu().numpy().astype(float),
                      params[:, [self.params.index(p) for p in PROPORTIONS]].cpu().numpy()
                      .astype(float), np.ones(len(params), bool))

    def _skeleton(self, params: torch.Tensor) -> torch.Tensor:
        """(B, J, 4, 4) pymomentum's own pose of every joint, on the pitch."""
        with torch.no_grad():
            skel = self._skeleton_cm(params)
        to = torch.tensor(TO_PITCH.T, dtype=torch.float32, device=self.device)
        world = torch.eye(4, device=self.device).repeat(len(params), len(self.names), 1, 1)
        world[..., :3, :3] = to @ roma.unitquat_to_rotmat(skel[..., 3:7])
        world[..., :3, 3] = skel[..., :3] @ to.T / 100
        return world

    def _keypoints(self, params: torch.Tensor) -> torch.Tensor:
        """(B, 23, 3) the fit's keypoints on the pitch for model parameters `params`."""
        with torch.no_grad():
            kp = self._keypoints_cm(self._skeleton_cm(params))
        return kp @ torch.tensor(TO_PITCH, dtype=torch.float32, device=self.device) / 100

    def _mhr_vertices(self, params: torch.Tensor) -> torch.Tensor:
        """(B, V, 3) MHR's own skinned body at IDENTITY with its correctives, on the pitch."""
        ident = torch.zeros(1, N_IDENTITY, device=self.device)
        ident[0, :len(IDENTITY)] = torch.tensor(IDENTITY, device=self.device)
        with torch.no_grad():
            v, _ = self.rig(ident, self._curled(params), None)
        return v @ torch.tensor(TO_PITCH, dtype=torch.float32, device=self.device) / 100

    def _mhr_correctives(self, params: torch.Tensor) -> torch.Tensor:
        """(B, V, 3) MHR's own pose correctives on the pitch."""
        with torch.no_grad():
            off = self.rig.pose_correctives_model(self._joint_parameters(params))
        return off @ torch.tensor(TO_PITCH, dtype=torch.float32, device=self.device) / 100

    # ── bodies for every player and frame ────────────────────────────────────────────────────

    def stance(self, posed: Motion, still: np.ndarray) -> np.ndarray:
        """(S - 1, 4) the pose below the root an estimated body stands in: every slot's rotation
        averaged over the fitted bodies standing still (`still`, a flag per row: below STILL_MPS in
        the viewer), the mean rotation matrix projected back onto the rotations; over every fitted
        body if none stands still."""
        rows = posed.rotation[still] if still.any() else posed.rotation
        mean = roma.special_procrustes(roma.unitquat_to_rotmat(
            torch.as_tensor(rows[:, 1:], dtype=torch.float64)).mean(0))
        return roma.rotmat_to_unitquat(mean).numpy()

    def motion(self, posed: Motion, player: np.ndarray, frame: np.ndarray, tracked: np.ndarray,
               facing: np.ndarray, stance: np.ndarray, velocity: np.ndarray) -> Motion:
        """Every player on every pose frame: P * N rows, frame by frame, in `tracked`'s order.

        posed, player, frame  the fitted rows, `player` in 0..N-1 and `frame` in 0..P-1
        tracked, velocity     (P, N, 2) each player's tracked point, and velocity in m/s, on each
                              pose frame
        facing                (P, N) the way an estimated body faces, radians from +x
        stance                (S - 1, 4) the pose it stands in, from `Avatar.stance`

        A fitted row is measured or not as `posed.measured` says: one fitted to joints a measured
        body lent (`trackviz.strides`) is placed as fitted and stays estimated. A gap of up to
        GAP_FRAMES between two measured frames is interpolated and kept as measured. A player
        with no row on a frame is estimated too: he stands in `stance` on the tracked point,
        turned to `facing`, his proportions his own or the clip's median, eased into and out of
        the measured frames around him over BLEND_FRAMES. And an estimated body slower than
        WALK_MPS keeps the nearest measured frame's whole posture for up to HOLD_FRAMES (a player
        on the ground stays there), fading over the second half to the body it has there.
        """
        n_frames, n_players = tracked.shape[:2]
        rotation = np.zeros((n_frames, n_players, len(BONES), 4))
        shift = np.zeros((n_frames, n_players, 3))
        own = np.tile(np.median(posed.proportions, 0), (n_players, 1))
        measured = np.zeros((n_frames, n_players), bool)
        given = np.zeros((n_frames, n_players), bool)
        rest_yaw = np.arctan2(-1.0, 0.0)                            # facing -y at rest
        rotation[:, :, 1:] = stance
        rotation[:, :, 0] = _yaw(facing - rest_yaw)
        shift[..., :2] = tracked
        for n in range(n_players):
            rows = np.flatnonzero(player == n)
            if not len(rows):
                continue
            rows = rows[np.argsort(frame[rows])]
            ks = frame[rows]
            own[n] = posed.proportions[rows[0]]
            rotation[ks, n] = posed.rotation[rows]
            shift[ks, n] = posed.shift[rows]
            measured[ks, n], given[ks, n] = posed.measured[rows], True
            for a, b, ra, rb in zip(ks[:-1], ks[1:], rows[:-1], rows[1:]):
                if 1 < b - a <= GAP_FRAMES + 1 and posed.measured[ra] and posed.measured[rb]:
                    t = (np.arange(a + 1, b) - a)[:, None] / (b - a)
                    rotation[a + 1:b, n] = _slerp(posed.rotation[ra], posed.rotation[rb],
                                                  t[..., None])
                    shift[a + 1:b, n] = (1 - t) * posed.shift[ra] + t * posed.shift[rb]
                    measured[a + 1:b, n] = True

        for n in range(n_players):
            near = np.flatnonzero(measured[:, n])
            slow = 1 - np.clip(np.linalg.norm(velocity[:, n], axis=-1) - WALK_MPS + 0.5, 0, 1)
            for f in np.flatnonzero(~measured[:, n]) if len(near) else ():
                edge = near[np.argmin(np.abs(near - f))]
                d = abs(f - edge)
                # a lent stride goes on in phase from the measured frame and is blended into the
                # next one in its joints; only a stance is eased here
                ease = (1 - d / (BLEND_FRAMES + 1)
                        if d <= BLEND_FRAMES and not given[f, n] else 0.0)
                hold = slow[f] * np.clip((HOLD_FRAMES - d) / (HOLD_FRAMES / 2), 0, 1)
                w = max(ease, hold)
                if w <= 0:
                    continue
                rotation[f, n] = _slerp(rotation[f, n], rotation[edge, n], w)
                carried = shift[edge, n] + np.r_[tracked[f, n] - tracked[edge, n], 0.0]
                shift[f, n] = (1 - w) * shift[f, n] + w * carried
        return Motion(rotation.reshape(-1, len(BONES), 4), shift.reshape(-1, 3),
                      np.tile(own, (n_frames, 1)), measured.ravel())

    def _lowest(self, motion: Motion) -> tuple[np.ndarray, np.ndarray]:
        """(B,) the height of each body's lowest vertex, and of its boots' lowest point."""
        with torch.no_grad():
            lows = [(self.skin(m)[..., 2].amin(1), self.skin(m, boots=True)[..., 2].amin(1))
                    for m in (motion[i:i + CHUNK] for i in range(0, len(motion), CHUNK))]
        body, boots = (torch.cat(low).cpu().numpy() for low in zip(*lows))
        return body, boots

    def ground(self, motion: Motion) -> Motion:
        """`motion` with every body resting on the turf, row by row, or its `lift` over it in a
        flight: on the lowest point of its boots, or on whatever part of it lies lower, a knee or
        a hip of a body that goes to ground, which a boot brought down to the turf would sink. A
        part within FLIGHT_SOLE_M under the soles is the pose's noise and bears no weight. Under
        the turf a body sinks, and over it with no flight it reads as floating."""
        body, boots = self._lowest(motion)
        shift = motion.shift.copy()
        shift[:, 2] -= np.minimum(boots, body + FLIGHT_SOLE_M) - (
            0.0 if motion.lift is None else motion.lift)
        return replace(motion, shift=shift)

    def flight(self, motion: Motion, n_players: int, rows: np.ndarray | None = None) -> Motion:
        """`motion` on the turf (`ground`) with the flights of the bodies `rows` flags lifted off
        it, the measured ones by default.

        A boot is in stance on a frame when one of its points within FLIGHT_SOLE_M of the turf
        moves across it slower than a planted foot's limit, STANCE_MPS plus STANCE_SHARE of the
        body's speed, coming into the frame or going out of it. A flight is up to FLIGHT_FRAMES
        frames in a row with no boot in stance, between two frames that have one. Through it the
        body rides the arc gravity gives a flight that long, g/2 t (T - t) over the turf, T from
        the last stance to the next: its height comes from how long it lasts, since the pose's
        own heights are too noisy to give it. A body resting on another part than a boot
        (`ground`) is supported, so going to ground is no flight. Rows are frame by frame,
        `n_players` to a frame; a body that stands in a stance has none, and one lent a stride
        has its own when `rows` flags it. The speeds are read between two rows of the kind flown
        alone, so a measured body's flight does not depend on the estimated frames next to it."""
        grounded = self.ground(replace(motion, lift=None))
        body, sole = self._lowest(grounded)
        with torch.no_grad():
            boots = self.skin(grounded, boots=True)[:, self.boots[3]].cpu().numpy()
        n_frames = len(motion) // n_players
        boots = boots.reshape(n_frames, n_players, -1, 3)
        measured = (motion.measured if rows is None else rows).reshape(n_frames, n_players)
        root = motion.shift.reshape(n_frames, n_players, 3)[..., :2]
        both = measured[1:] & measured[:-1]
        none = np.zeros((1, n_players), bool)
        ahead, behind = np.r_[both, none], np.r_[none, both]
        frame, slot = np.arange(n_frames)[:, None], np.arange(n_players)
        gap = (root[np.where(ahead, frame + 1, frame), slot]
               - root[np.where(behind, frame - 1, frame), slot])
        speed = np.linalg.norm(gap, axis=-1) / np.maximum(ahead + behind.astype(int), 1)
        limit = STANCE_MPS + STANCE_SHARE * speed * POSE_FPS
        step = np.where(both[..., None], np.linalg.norm(np.diff(boots[..., :2], axis=0), axis=-1),
                        np.inf) * POSE_FPS                                         # (F-1, N, M)
        edge = np.full((1, *step.shape[1:]), np.inf)
        slow = np.minimum(np.r_[edge, step], np.r_[step, edge]) < limit[..., None]
        stance = (slow & (boots[..., 2] < FLIGHT_SOLE_M)).any(-1)
        stance |= (body + FLIGHT_SOLE_M < sole).reshape(n_frames, n_players)
        lift = np.zeros((n_frames, n_players))
        for n in range(n_players):
            up = measured[:, n] & ~stance[:, n]
            edges = np.flatnonzero(np.diff(np.r_[0, up.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):         # up on frames a to b - 1
                if (b - a <= FLIGHT_FRAMES and a > 0 and b < n_frames
                        and measured[a - 1, n] and measured[b, n]):
                    t = np.arange(1, b - a + 1) / POSE_FPS
                    lift[a:b, n] = GRAVITY / 2 * t * ((b - a + 1) / POSE_FPS - t)
        return self.ground(replace(motion, lift=lift.ravel()))

    def give_way(self, motion: Motion, n_players: int) -> tuple[Motion, float]:
        """`motion` with no trunk (TRUNK) passing through another: where one trunk has a vertex
        inside the ground plan of another within REACH_M on a frame, the two are pushed apart along
        the line between their roots, by bisection, until none has. An estimated body gives way to a
        measured one entirely, since the measured body is the data and the estimated one a
        stand-in; two of a kind share the push, since two bodies cannot stand in one place whatever
        put them there. A push is widened and eased over BLEND_FRAMES either side, so a body never
        jumps, and an estimated body's fades to none as the player turns measured, since his
        measured frames are data too. Rows are frame by frame, `n_players` to a frame. Returns the
        motion and the largest push, in metres."""
        part = np.array([segment(n) for n in self.names])[self.index[:, 0].cpu().numpy()]
        trunk = np.flatnonzero(np.isin(part, TRUNK))
        n_frames = len(motion) // n_players
        measured = motion.measured.reshape(n_frames, n_players)
        root = motion.shift.reshape(n_frames, n_players, 3)[..., :2]
        gap = np.linalg.norm(root[:, :, None] - root[:, None], axis=-1)
        pairs = np.argwhere(np.triu(gap <= REACH_M, 1))                      # (f, i, j)
        rows = np.unique(np.r_[pairs[:, 0] * n_players + pairs[:, 1],
                               pairs[:, 0] * n_players + pairs[:, 2]])
        plan = {}
        with torch.no_grad():
            for c in range(0, len(rows), CHUNK):
                v = self.skin(motion[rows[c:c + CHUNK]])[:, trunk, :2]
                plan.update(zip(rows[c:c + CHUNK].tolist(), v.cpu().numpy()))
        # an estimated body's pushes fade on its measured frames; a shared push does not
        one_sided, shared = np.zeros((n_frames, n_players, 2)), np.zeros((n_frames, n_players, 2))
        for f, i, j in pairs:
            own, other = plan[f * n_players + i], plan[f * n_players + j]
            hull, own_hull = Delaunay(other), Delaunay(own)

            def overlap(step: np.ndarray) -> bool:
                """Whether either trunk has a vertex inside the other's plan, `own` moved by
                `step`: both ways, since two plans can cross with neither's vertex in the other's
                hull one way only."""
                return bool((hull.find_simplex(own + step) >= 0).any()
                            or (own_hull.find_simplex(other - step) >= 0).any())

            if not overlap(np.zeros(2)):
                continue
            away = root[f, i] - root[f, j]
            far = float(np.linalg.norm(away))
            u = away / far if far > 1e-6 else np.array([1.0, 0.0])
            lo, hi = 0.0, REACH_M
            for _ in range(16):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if overlap(mid * u) else (lo, mid)
            for k, sign, alone in ((i, 1.0, measured[f, j]), (j, -1.0, measured[f, i])):
                if measured[f, k] == measured[f, [i, j]].min() == measured[f, [i, j]].max():
                    move, into = sign * hi / 2 * u, shared
                elif not measured[f, k] and alone:
                    move, into = sign * hi * u, one_sided
                else:
                    continue
                if np.linalg.norm(move) > np.linalg.norm(into[f, k]):
                    into[f, k] = move
        shift = motion.shift.reshape(n_frames, n_players, 3).copy()
        width, frames = 2 * BLEND_FRAMES + 1, np.arange(n_frames)
        for push, fade in ((one_sided, True), (shared, False)):
            for i in np.flatnonzero(push.any(axis=(0, 2))):
                size = np.linalg.norm(push[:, i], axis=1)
                wide = np.array([size[max(f - BLEND_FRAMES, 0):f + BLEND_FRAMES + 1].max()
                                 for f in range(n_frames)])
                eased = np.convolve(np.pad(wide, BLEND_FRAMES, mode="edge"),
                                    np.ones(width) / width, "valid")
                pushed = np.flatnonzero(size > 0)
                nearest = pushed[np.abs(pushed[None] - frames[:, None]).argmin(1)]
                own = np.flatnonzero(measured[:, i]) if fade else np.array([], int)
                away = (np.abs(own[None] - frames[:, None]).min(1) if len(own)
                        else np.full(n_frames, np.inf))
                eased = eased * np.clip(away / (BLEND_FRAMES + 1), 0, 1)
                shift[:, i, :2] += eased[:, None] * push[nearest, i] / size[nearest, None]
        largest = float(max(np.linalg.norm(one_sided, axis=-1).max(),
                            np.linalg.norm(shared, axis=-1).max()))
        return replace(motion, shift=shift.reshape(-1, 3)), largest

    def plant(self, motion: Motion, n_players: int, mask: np.ndarray | None = None
              ) -> tuple[Motion, dict[str, float]]:
        """`motion` with feet that stay where they stand, on the rows `mask` flags, the measured
        ones by default.

        The pose file's own stance foot slides, so the feet are planted after the fit. A sole vertex
        is down in proportion to exp(-z^2 / 2 SOLE_SIGMA_M^2) on the grounded bodies, Tu et al.
        2025's soft contact (eq. 7), faded where it moves faster than a planted foot (STANCE_MPS),
        and held fixed through the optimisation. The legs (LEGS) turn and the root moves, from the
        fitted bodies, to minimise their sliding term (the horizontal travel of every down vertex
        between a player's consecutive frames, SLIDE), their penetration term (any vertex under the
        turf, PENETRATION) and one leg inside the other (the spheres of `_limbs`, LEGS_APART), which
        a turned leg must not bring about, against how far the corrections go (KEEP on the angles,
        ROOT_KEEP on the root, which the tracking places) and how fast they change (STEADY on their
        second difference): GVHMR's inverse kinematics on the legs (Shen et al. 2024, 3.2), solved
        as one optimisation over the clip on the GPU. Rows are frame by frame, `n_players` to a
        frame; the rows `mask` leaves out stay as they are. Returns the motion grounded again, and
        what it changed.
        """
        dev, n = self.device, len(motion)
        legs = torch.tensor([BONES.index(b) for b in LEGS], device=dev)
        rot = roma.unitquat_to_rotmat(torch.as_tensor(motion.rotation, dtype=torch.float32,
                                                      device=dev))
        prop = torch.as_tensor(motion.proportions, dtype=torch.float32, device=dev)
        root = torch.as_tensor(motion.shift, dtype=torch.float32, device=dev)
        live = torch.as_tensor(motion.measured if mask is None else mask, device=dev)
        rows = torch.arange(n, device=dev)
        nxt, prev = (rows + n_players).clamp(max=n - 1), (rows - n_players).clamp(min=0)
        pair = (rows + n_players < n) & live & live[nxt]
        mid = pair & (rows >= n_players) & live[prev]
        # held on the points a boot stands on: its whole surface would not fit the card
        vertices, _, source, stand = self.boots
        vertices, dense = vertices[stand], self._dense[source[stand]]

        def capped(u: torch.Tensor, cap: float) -> torch.Tensor:
            norm = u.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            return u * (cap * torch.tanh(norm / cap) / norm)

        def corrections(u: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            turn = capped(u, TURN_CAP_RAD) * live[:, None, None]
            move = torch.cat([capped(m[:, :2], ROOT_CAP_M), m[:, 2:]], 1) * live[:, None]
            return turn, move

        def bodies(turn: torch.Tensor, move: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """The slots' turns, the boots' standing points and the legs' spheres' centres."""
            r = rot.clone()
            r[:, legs] = r[:, legs] @ roma.rotvec_to_rotmat(turn)
            world, _ = self._pose(r, root + move, prop)
            spot = world[:, self._limbs["carrier"]]
            centres = (spot[..., :3, :3] @ self._limbs["local"][..., None])[..., 0]
            return (r, _lbs(world @ self._unbind, vertices[None], dense),
                    centres + spot[..., :3, 3])

        def travel(v: torch.Tensor, down: torch.Tensor, power: int = 2) -> torch.Tensor:
            """The down points' squared travel to the next frame, or (power 1, no gradient) its
            length, averaged with both frames' weights."""
            step = (v[nxt, :, :2] - v[:, :, :2]).square().sum(-1)
            step = step if power == 2 else step.sqrt()
            both = down * down[nxt] * pair[:, None]
            return (both * step).sum() / both.sum().clamp(min=1.0)

        def speed(xy: torch.Tensor) -> torch.Tensor:
            """Per row, the speed of `xy` (B, ..., 2) from its player's neighbouring frames."""
            ahead, behind = pair, (rows >= n_players) & live & live[prev]
            span = (ahead.float() + behind.float()).clamp(min=1.0) / POSE_FPS
            gap = xy[torch.where(ahead, nxt, rows)] - xy[torch.where(behind, prev, rows)]
            return gap.norm(dim=-1) / span.view(-1, *[1] * (gap.dim() - 2))

        u = torch.zeros(n, len(LEGS), 3, device=dev, requires_grad=True)
        m = torch.zeros(n, 3, device=dev, requires_grad=True)
        with torch.no_grad():
            _, start, _ = bodies(*corrections(u, m))
            low = torch.exp(-start[..., 2].clamp(min=0).square() / (2 * SOLE_SIGMA_M ** 2))
            limit = STANCE_MPS + STANCE_SHARE * speed(root[:, :2])[:, None]
            slow = torch.exp(-torch.relu(speed(start[..., :2]) - limit).square()
                             / (2 * STANCE_FADE_MPS ** 2))
            down = low * slow
            before = (travel(start, down).sqrt().item(), travel(start, down, 1).item())
        opt = torch.optim.Adam([u, m], lr=PLANT_RATE)
        for _ in range(PLANT_ITERATIONS):
            opt.zero_grad()
            turn, move = corrections(u, m)
            _, v, centres = bodies(turn, move)
            steady = sum(((c[nxt] - 2 * c + c[prev])[mid]).square().mean() for c in (turn, move))
            apart = (self._entered(centres) * live).sum() / live.sum().clamp(min=1)
            loss = (SLIDE * travel(v, down) + PENETRATION * torch.relu(-v[..., 2]).square().mean()
                    + KEEP * turn[live].square().mean() + ROOT_KEEP * move[live, :2].square().mean()
                    + STEADY * steady + LEGS_APART[1] * apart)
            loss.backward()
            opt.step()
        with torch.no_grad():
            turn, move = corrections(u, m)
            r, v, _ = bodies(turn, move)
            after = (travel(v, down).sqrt().item(), travel(v, down, 1).item())
            planted = replace(motion, rotation=roma.rotmat_to_unitquat(r).cpu().numpy(),
                              shift=(root + move).cpu().numpy())
            angle, shift = turn.norm(dim=-1)[live], move[live, :2].norm(dim=-1)
            report = {"slide_rms_before_m": before[0], "slide_rms_after_m": after[0],
                      "slide_mean_before_m": before[1], "slide_mean_after_m": after[1],
                      "down_share": float((down > 0.5).float().mean().item()),
                      "turn_median_deg": float(np.degrees(angle.median().item())),
                      "turn_p95_deg": float(np.degrees(angle.quantile(0.95).item())),
                      "root_median_m": float(shift.median().item()),
                      "root_max_m": float(shift.max().item())}
        return self.ground(planted), report

    # ── what the viewer takes ────────────────────────────────────────────────────────────────

    def mesh(self) -> dict[str, np.ndarray]:
        """The body and its boots as the viewer draws them, at rest on the pitch.

        A vertex is one position with one texture coordinate, so a seam in the texture splits it
        in two; each copy keeps its vertex's normal, taken on the whole surface so the seam does not
        show. The boots come after the body and point at BOOT_UV, which the kit's texture colours
        as boots. Keys: position, normal, uv, index (into the rig's joints), weight, faces, source
        (the vertex each came from).
        """
        vertices, faces = self.vertices.cpu().numpy(), self.faces.cpu().numpy()
        corner = np.stack([faces.ravel(), self.face_uv.cpu().numpy().ravel()], 1)
        pairs, which = np.unique(corner, axis=0, return_inverse=True)
        boot_vertices, boot_faces, boot_source = (t.cpu().numpy() for t in self.boots[:3])
        source = np.r_[pairs[:, 0], boot_source]
        normal = np.r_[vertex_normals(vertices, faces)[pairs[:, 0]],
                       vertex_normals(boot_vertices, boot_faces)]
        return {"position": np.r_[vertices[pairs[:, 0]], boot_vertices].astype(np.float32),
                "normal": normal.astype(np.float32),
                "uv": np.r_[self.uv.cpu().numpy()[pairs[:, 1]],
                            np.tile(BOOT_UV, (len(boot_vertices), 1))].astype(np.float32),
                "index": self.index.cpu().numpy()[source].astype(np.uint8),
                "weight": np.rint(self.weight.cpu().numpy()[source] * WEIGHT_STEPS)
                .astype(np.uint8),
                "faces": np.r_[which.reshape(-1, 3), boot_faces + len(pairs)].astype(np.uint32),
                "source": source}

    def skeleton(self) -> dict[str, list]:
        """The rig as the viewer composes it, on the pitch in metres: each joint's name, parent,
        offset and pre-rotation (x, y, z, w); how each of PROPORTIONS moves each offset; the
        root's rest pose; which joint each turning slot turns, and how many twist slots follow;
        each twist joint's chain slot and share of its angle, the angle read off the slot's turn
        as atan2(R21, R11); and each finger joint's fixed turn (x, y, z, w)."""
        r = self._rig
        root = r["body_world"] @ torch.cat([torch.cat([self.pre[1], self.offset[1, :, None]], 1),
                                            torch.tensor([[0.0, 0, 0, 1]], device=self.device)])
        q = lambda m: roma.rotmat_to_unitquat(m).cpu().numpy().round(7).tolist()  # noqa: E731
        return {"names": list(self.names), "parent": list(self.parent),
                "offset": self.offset.cpu().numpy().round(6).tolist(), "pre": q(self.pre),
                "lengths": self.lengths.cpu().numpy().round(6).tolist(),
                "root": {"position": root[:3, 3].cpu().numpy().round(6).tolist(),
                         "rotation": q(root[:3, :3])},
                "slots": r["slot"].cpu().numpy().tolist(), "twist_slots": len(TWISTS),
                "twist": r["twist"].cpu().numpy().tolist(),
                "share": r["share"].cpu().numpy().round(6).tolist(),
                "fingers": r["fingers"].cpu().numpy().tolist(), "curl": q(r["curl"])}


def quantize(motion: Motion) -> tuple[Motion, np.ndarray]:
    """`motion` with its rotations rounded as the viewer receives them (`trackviz.rotations`), and
    those bytes (B, S, 5). The offside line and the touches are read off the rounded bodies."""
    packed = rotations.pack(motion.rotation)
    return replace(motion, rotation=rotations.unpack(packed)), packed


def compress(offsets: torch.Tensor, k: int, sample: int = 8192
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pose correctives `offsets` (B, V, 3) as the viewer takes them: a basis (k, V, 3) in
    float16, the first k principal directions of at most `sample` evenly spread bodies' offsets
    (`principal`), and each body's coefficients on it as int8 codes (B, k) times a scale per
    component (k,). Code times scale, times the basis, is what both the page and `Avatar.skin`
    add to the mesh."""
    basis = principal(offsets[np.linspace(0, len(offsets) - 1, min(sample, len(offsets)))
                              .astype(int)], k)
    return (basis, *encode(offsets, basis))


def principal(offsets: torch.Tensor, k: int) -> np.ndarray:
    """(k, V, 3) float16: the first k principal directions of the bodies' pose correctives
    `offsets` (S, V, 3), each scaled so a body's coefficient on it is of the order of one; as
    many as there are bodies where they are fewer than k."""
    rows = offsets.reshape(len(offsets), -1).float()
    lam, vec = torch.linalg.eigh((rows @ rows.T).double())
    lam, vec = lam.flip(0)[:k].clamp(min=1e-30), vec.flip(1)[:, :k]
    return ((vec / lam.sqrt()).T.float() @ rows).to(torch.float16).reshape(len(lam), -1, 3) \
        .cpu().numpy()


def encode(offsets: torch.Tensor, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each body's pose correctives `offsets` (B, V, 3) on `basis` (K, V, 3, float16): int8 codes
    (B, K) and a scale per component (K,), the largest coefficient at 127."""
    b = torch.as_tensor(basis, device=offsets.device).double().reshape(len(basis), -1)
    flat = offsets.reshape(len(offsets), -1)
    return quantise(torch.cat([flat[i:i + CHUNK].double() @ b.T
                               for i in range(0, len(flat), CHUNK)]))


def quantise(coef: torch.Tensor, by: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (B, K) as int8 codes and a scale per component (K,): the largest coefficient
    of the rows `by` flags, every row by default, at 127, and a larger one held there."""
    kept = coef if by is None else coef[torch.as_tensor(by, device=coef.device)]
    scale = (kept.abs().amax(0) / 127).clamp(min=1e-12)
    codes = torch.round(coef / scale).clamp(-127, 127).to(torch.int8)
    return codes.cpu().numpy(), scale.float().cpu().numpy()


def _winding(points: torch.Tensor, surface: torch.Tensor, tri: torch.Tensor, body: torch.Tensor
             ) -> torch.Tensor:
    """(K,) how many times a surface winds round each of `points` (K, 3): the solid angle its
    triangles fill as seen from the point, each signed by the side it shows, over the whole
    sphere's. 1 inside a closed surface whose triangles face outwards and 0 outside it, however
    it folds; a little under 1 deep inside a tube open at one far end. `surface` (B, A, 3) holds
    a surface a body, `tri` (F, 3) its triangles and `body` (K,) the surface each point is read
    against; WIND_CHUNK points are summed at once."""
    turns = []
    for i in range(0, len(points), WIND_CHUNK):
        corner = surface[body[i:i + WIND_CHUNK]][:, tri] - points[i:i + WIND_CHUNK, None, None]
        a, b, c = corner.unbind(2)                                          # (k, F, 3) each
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        solid = torch.atan2((a * torch.cross(b, c, dim=-1)).sum(-1),
                            la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la
                            + (c * a).sum(-1) * lb)
        turns.append(solid.sum(-1) / (2 * torch.pi))
    return torch.cat(turns) if turns else points.new_zeros(0)


def _lbs(transforms: torch.Tensor, vertices: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    """Linear blend skinning: `vertices` (B or 1, V, 3) by `transforms` (B, J, 4, 4) with the
    weights `dense` (V, J), one GEMM for the blend: (B, V, 3)."""
    blend = torch.einsum("vj,bjmn->bvmn", dense, transforms[:, :, :3])
    homogeneous = torch.cat([vertices, torch.ones_like(vertices[..., :1])], -1)
    return torch.einsum("bvmn,bvn->bvm", blend, homogeneous.expand(len(blend), -1, -1))


def _euler(r: torch.Tensor) -> torch.Tensor:
    """Rz(z) Ry(y) Rx(x) of Euler angles r (..., 3), as Momentum turns a joint."""
    c, s = r.cos(), r.sin()
    cx, cy, cz, sx, sy, sz = c[..., 0], c[..., 1], c[..., 2], s[..., 0], s[..., 1], s[..., 2]
    return torch.stack([cy * cz, -cx * sz + sx * sy * cz, sx * sz + cx * sy * cz,
                        cy * sz, cx * cz + sx * sy * sz, -sx * cz + cx * sy * sz,
                        -sy, sx * cy, cx * cy], -1).reshape(*r.shape[:-1], 3, 3)


def _rx(angle: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) turns of `angle` radians about x."""
    zero = torch.zeros_like(angle)
    return _euler(torch.stack([angle, zero, zero], -1))


def _qapply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`v` (..., 3) turned by unit quaternions `q` (..., 4), (x, y, z, w)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _landmarks(rest: np.ndarray) -> dict[str, int]:
    """The vertices of MHR's mean body at rest (centimetres, MHR's frame) standing for the COCO
    keypoints MHR has no joint for: the nose the head's frontmost midline point, each ear a side
    point at the ear's height, each heel the foot's rearmost point and its toes its foremost, the
    big toe inmost and the small one outmost."""
    x, y, z = rest.T
    head = np.flatnonzero(y > 150)
    out = {"nose": int(head[np.argmax(np.where(np.abs(x[head]) < 1.0, z[head], -np.inf))])}
    ear = head[(np.abs(y[head] - 158.0) < 4.0) & (np.abs(z[head] - 2.0) < 4.0)]
    out["left_ear"], out["right_ear"] = int(ear[np.argmax(x[ear])]), int(ear[np.argmin(x[ear])])
    for s, side in (("left", 1.0), ("right", -1.0)):
        foot = np.flatnonzero((y < 6.0) & (side * x > 5.0))
        out[f"{s}_heel"] = int(foot[np.argmin(z[foot])])
        front = foot[z[foot] > z[foot].max() - 3.0]
        out[f"{s}_big_toe"] = int(front[np.argmin(np.abs(x[front]))])
        out[f"{s}_small_toe"] = int(front[np.argmax(np.abs(x[front]))])
    return out


def _in_steps(weight: torch.Tensor) -> torch.Tensor:
    """Weights rounded to steps of 1/WEIGHT_STEPS, the rounding made up on the largest (column 0),
    so each row still sums to one exactly."""
    q = torch.round(weight * WEIGHT_STEPS)
    q[:, 0] += WEIGHT_STEPS - q.sum(1)
    return q / WEIGHT_STEPS


def _boots(avatar: Avatar) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each foot's boot, the left one first: the foot's own surface up to BOOT_COLLAR_M above the
    ankle, stood off the skin by BOOT_SKIN_M and by BOOT_SOLE_M under the foot, with its collar
    cut level and its lip turned in to the skin, under the sock. Returns the vertices, the
    triangles, each vertex's source vertex, and the vertices of each boot's convex hull, the
    points it stands on."""
    v, faces = avatar.vertices.cpu().numpy().astype(float), avatar.faces.cpu().numpy()
    normals = vertex_normals(v, faces)
    part = np.array([segment(n) for n in avatar.names])[avatar.index[:, 0].cpu().numpy()]
    parts, tris, sources, hulls, count = [], [], [], [], 0
    for s in "lr":
        top = avatar.rest[avatar.names.index(f"{s}_talocrural"), 2, 3].item() + BOOT_COLLAR_M
        mine = np.isin(part, [f"{s}_lowleg", f"{s}_foot", f"{s}_ball"])
        # every triangle that reaches under the collar: what stands over it is brought down to it
        used, tri = np.unique(faces[mine[faces].all(1) & (v[faces, 2] < top).any(1)],
                              return_inverse=True)
        tri = tri.reshape(-1, 3)
        under = np.clip((-normals[used, 2] - 0.2) / 0.5, 0, 1)
        under = under * under * (3 - 2 * under)               # 0 on the upper, 1 under the foot
        shell = v[used] + normals[used] * BOOT_SKIN_M
        shell[:, 2] -= under * (BOOT_SOLE_M - BOOT_SKIN_M)
        # the collar's edge is every edge only one triangle has; its lip follows it on the skin
        edges = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
        _, where, times = np.unique(np.sort(edges, 1), axis=0, return_inverse=True,
                                    return_counts=True)
        rim = edges[times[where.ravel()] == 1]
        ring, ends = np.unique(rim, return_inverse=True)
        a, b = ends.reshape(-1, 2).T + len(used)
        points = np.r_[shell, v[used][ring] + normals[used][ring] * BOOT_RIM_M]
        points[:, 2] = np.minimum(points[:, 2], top)
        tri = np.r_[tri, np.c_[rim[:, 1], rim[:, 0], a], np.c_[rim[:, 1], a, b]]
        parts.append(points.astype(np.float32))
        tris.append(tri + count)
        sources.append(np.r_[used, used[ring]])
        hulls.append(ConvexHull(points).vertices + count)
        count += len(points)
    return tuple(torch.as_tensor(np.concatenate(a), device=avatar.device)
                 for a in (parts, tris, sources, hulls))


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit vertex normals, each the area-weighted sum of its triangles' normals."""
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                 vertices[faces[:, 2]] - vertices[faces[:, 0]])
    out = np.zeros_like(vertices, dtype=float)
    for c in range(3):
        np.add.at(out, faces[:, c], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _runs(frame: np.ndarray, player: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end of each run of consecutive frames of one player, rows sorted by both."""
    starts = run_starts(frame, player)
    return starts, np.r_[starts[1:], len(frame)]


def smooth(joints: np.ndarray, frame: np.ndarray, player: np.ndarray,
           sharp: np.ndarray | None = None, window: int = SG_WINDOW) -> np.ndarray:
    """The joints the fit sees: centred Savitzky-Golay over `window` frames on every joint
    coordinate, within each stretch of a run where the joint is resolved and at least that long;
    the rest as it came. Where `sharp` (B,), from 0 to 1, is above 0, the legs' joints
    (LEGS_SEEN) take that share of the same filter over SG_STRIKE frames, which keeps a kick
    (`strikes`). Rows sorted by player and frame."""
    out = joints.astype(float).copy()
    flat = out.reshape(len(out), -1)
    for i, j in zip(*_runs(frame, player)):
        if j - i < window:
            continue
        whole = np.isfinite(flat[i:j]).all(0)
        flat[i:j, whole] = savgol_filter(flat[i:j, whole], window, SG_ORDER, axis=0)
        for c in np.flatnonzero(~whole):
            ok = np.isfinite(flat[i:j, c])
            cut = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
            for a, b in zip(cut[::2], cut[1::2]):
                if b - a >= window:
                    flat[i + a:i + b, c] = savgol_filter(flat[i + a:i + b, c], window, SG_ORDER)
    if sharp is not None and sharp.any():
        legs = [JOINTS.index(j) for j in LEGS_SEEN]
        short = smooth(joints, frame, player, window=SG_STRIKE)[:, legs]
        w = sharp[:, None, None]
        out[:, legs] = np.where(w > 0, (1 - w) * out[:, legs] + w * short, out[:, legs])
    return out


def strikes(frame: np.ndarray, player: np.ndarray, kicks: list[tuple[int, int]]) -> np.ndarray:
    """(B,) how sharp each row is kept, 0 to 1 (`smooth`): 1 within STRIKE_FRAMES of a kick of
    its player, `kicks` giving each one's (player, frame), fading to 0 over STRIKE_FADE more."""
    sharp = np.zeros(len(frame))
    for who, at in kicks:
        mine = player == who
        near = 1 - (np.abs(frame[mine] - at) - STRIKE_FRAMES) / STRIKE_FADE
        sharp[mine] = np.maximum(sharp[mine], np.clip(near, 0, 1))
    return sharp


def rigid(joints: np.ndarray, player: np.ndarray) -> np.ndarray:
    """(B,) how far each row of `joints` (B, 29, 3) is a rigid body, 0 to 1: the narrower of its
    shoulders and its hips against the player's own median width, 1 from WIDTH_SHARE of it up
    and falling to 0 at no width. A row with neither resolved counts as rigid."""
    out = np.ones(len(joints))
    for a, b in (("lShoulder", "rShoulder"), ("lHip", "rHip")):
        width = np.linalg.norm(joints[:, JOINTS.index(a)] - joints[:, JOINTS.index(b)], axis=-1)
        for who in np.unique(player):
            mine = player == who
            if np.isfinite(width[mine]).any():
                share = width[mine] / (WIDTH_SHARE * np.nanmedian(width[mine]))
                out[mine] = np.minimum(out[mine], np.nan_to_num(np.clip(share, 0, 1), nan=1.0))
    return out


def _yaw(angle: np.ndarray) -> np.ndarray:
    """Unit quaternions (..., 4) turning `angle` radians about z."""
    return np.stack([np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2),
                     np.cos(angle / 2)], -1)


def _slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Unit quaternions (..., 4) from `a` to `b` the short way, at `t` in [0, 1]."""
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    theta = np.arccos(np.clip(np.abs(d), 0.0, 1.0))
    s = np.sin(theta)
    near = s < 1e-6
    wa = np.where(near, 1 - t, np.sin((1 - t) * theta) / np.where(near, 1.0, s))
    wb = np.where(near, t, np.sin(t * theta) / np.where(near, 1.0, s))
    q = wa * a + wb * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _heading(q: np.ndarray) -> np.ndarray:
    """The way a body whose root is turned by `q` (..., 4) faces on the pitch, radians from +x: its
    rest forward, -y, turned by q."""
    forward = np.array([0.0, -1.0, 0.0])
    twice = 2 * np.cross(q[..., :3], forward)
    v = forward + q[..., 3:] * twice + np.cross(q[..., :3], twice)
    return np.arctan2(v[..., 1], v[..., 0])
