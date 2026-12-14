"""The ball between two contacts, as a football moves, and the contacts themselves.

A tracked ball is a point every tenth of a second. Drawn as it comes it floats: it gains speed with
nothing touching it, a bounce costs it nothing and it never quite lands. Here the ball between two
contacts is one trajectory of a point mass, `Flight`, simulated forward (`fly`) and fitted to the
tracking (`fit`), as Grad et al. 2026 fit each segment between two pivot points ("Physics-Based 3D
Ball Trajectory Reconstruction from Monocular Soccer Video: A Multi-Model Benchmark", sections 3
and 4):

- in the air, gravity, a drag that falls through the drag crisis and a lift across the velocity
  for the spin, with the forces, the constants and the coefficients of Goff & Carré 2012
  ("Investigations into soccer aerodynamics via trajectory analysis and dust experiments") and
  the spin as a lift and a side coefficient, which Grad et al. take from Myers & Mitchell 2013;
- at a bounce, a restitution in the range FIFA rates a natural pitch by, and a friction that takes
  speed across the turf off the ball and turns it into spin, until the ball rolls;
- on the turf, the same friction while the ball slides, as it does off a firm low pass, and a
  rolling resistance in FIFA's range once it rolls.

Gravity is fixed, so a height is never bought with a lighter ball, and the simplest model that
follows the tracking is kept: the spin is fitted only where the ball's path across the turf bends.
A flight is a closed form, cubic pieces between nodes with every bounce a node on the turf, so a
renderer reads it at any time and at any frame rate. It ends with the speed its rim then has,
and the flight that leaves the same contact starts with the part of it along its own way: a
touch moves the ball's centre and leaves that much of its spin, so a ball that comes rolling
and is let through rolls on, where one that started sliding again would have to leave faster
than it came, and one struck back or across its way leaves sliding, as a struck ball does.

The contacts are read off the tracking and off a body. A free ball only slows along its own way
and falls, so what its velocity gains or turns is a touch: `changes` reads that on every frame,
and `contact` the instant, the place and the velocities either side of one, clear of the frames
the provider's filter spreads it over. `leaving` is the way a kicked ball leaves, `strike` the
frame and the foot whose boot swings fastest along it, `against` where the ball sits on a body,
on the side its velocity changes towards, since a body pushes a ball and never pulls it,
`aside` the shift that takes a ball off a body it is drawn over, `level` the point of a body
at the ball's height, `carry_touches` the touches inside a carry, `held` a ball a player carries,
and `let_fall` brings down one the tracking leaves hanging in the air with play stopped.

The constants, and where each comes from:

- The air. A football of MASS_KG and cross-section AREA_M2 in air of AIR_KGM3 (Goff & Carré,
  section 2); drag and lift are 1/2 C rho A v^2, so a coefficient C is an acceleration of
  C * AERO * v^2. With no spin the drag coefficient is CD_FAST above the drag crisis (their
  section 4) and, read off their Figure 5, about CD_SLOW below it, the crisis near CRISIS_AT_MPS
  and CRISIS_MPS wide as a logistic step. The lift coefficient levels off under LIFT_MAX
  (Figure 3).
- The pitch. FIFA's Natural-Pitch Rating System (2022) calls a pitch unacceptable when a dropped
  ball rebounds under 0.45 m or over 1.15 m, or when a ball rolled off a ramp rolls under 3 m or
  over 15 m. The drop is from DROP_M and the ramp RAMP_M high in FIFA's turf manual (FIFA Quality
  Programme for Football Turf, Test Manual I, Test Methods 2024-01 and 2024-02), taken as the tests
  of a natural pitch too, which name the same apparatus. A rebound to h is a restitution of
  sqrt(h / DROP_M), RESTITUTION; a hollow sphere leaves the ramp rolling at sqrt(1.2 g RAMP_M), and
  stopping in d metres is a deceleration of that speed squared over 2 d, ROLL_MPS2. No open
  measurement of a football's sliding friction on grass was found, so FRICTION is a wide range the
  fit lands inside. PITCH is what a flight starts from: a rebound to 0.8 m and a roll of 7 m, the
  middle of FIFA's excellent bands, and the middle of FRICTION.
- The turf's mechanics. A thin hollow sphere that slides has lost SLIP_SHARE of its slip in
  speed by the time it rolls, and its rim gains SPIN_GAIN times what its centre loses. A rebound
  that would rise less than ROLL_HOP_M rolls. The simulation steps STEP_S and keeps a node of the
  closed form every NODE_S, the closed form within a millimetre of the steps
  (tests/test_ball.py).
- The fit. The end of a flight weighs END times a sample; each of the pitch's three numbers is
  held to its start as if the whole of its range were PRIOR metres on every sample, and the
  spin as if a unit of lift were SPIN_PRIOR metres; the spin is fitted only where the tracking
  stays SPIN_M to the side of the flight without it; a sample that enters a body weighs SOLID
  times its depth, and ten and a hundred times that while the flight still enters one, the
  flight keeping CLEAR_M off every body. The tracking's height at or above ROLL_Z_M is the ball
  in the air, and above AIRBORNE_M clearly so: a flight is never that low there, each such
  sample weighing LANDED times the tracking's height over AIRBORNE_M, nor over AIRBORNE_M where
  the tracking is under ROLL_Z_M, at LANDED times its height over it.
- The contacts. A kicked ball is read at its fastest within LEAVE_S, and a touch inside a carry
  is the end of a forward swing of the boot within SWING_FRAMES. The provider's positions come
  filtered, and a touch shows on the frames within SPREAD_S of it, so the velocity either side
  of a frame is a line through the SPAN_S that end, or start, SPREAD_S from it. A touch changes
  the ball's velocity by TOUCH_MPS or more, what gravity changes in a tenth of a second and more
  than the tracked ball's velocity changes with no touch near; a change of CHANGE_MPS or more is
  a contact whether an event lists it or not; both read on the tracking of the pose matches
  (docs/research/checks/render3d_contacts.py). A body is met at the ball's height within SLAB_M,
  and a ball that stays up longer than HELD_S past its own fall beside one player is in his
  hands. A ball another body leaves no room for on the side asked, or that would end off the
  part it sits on, is tried FAN_RAD further round at a time (`against`), and one drawn over a
  body is moved off it the shortest of WAYS level ways (`aside`), both steps of a search and no
  measure of the data.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .offside import BALL_RADIUS_M

GRAVITY = 9.81
# the air (Goff & Carré 2012, section 2, section 4 and Figures 3 and 5)
MASS_KG, AREA_M2, AIR_KGM3 = 0.424, 0.0375, 1.2
AERO = AIR_KGM3 * AREA_M2 / (2 * MASS_KG)
CD_SLOW, CD_FAST, CRISIS_AT_MPS, CRISIS_MPS = 0.47, 0.17, 12.5, 0.8
LIFT_MAX = 0.4
# the pitch (FIFA's natural-pitch rating, on the tests of its turf manual)
DROP_M, RAMP_M = 2.0, 1.0
RESTITUTION = (float(np.sqrt(0.45 / DROP_M)), float(np.sqrt(1.15 / DROP_M)))
ROLL_MPS2 = (1.2 * GRAVITY * RAMP_M / (2 * 15.0), 1.2 * GRAVITY * RAMP_M / (2 * 3.0))
FRICTION = (0.2, 1.0)
PITCH = (float(np.sqrt(0.8 / DROP_M)), 1.2 * GRAVITY * RAMP_M / (2 * 7.0), 0.6)
SLIP_SHARE, SPIN_GAIN = 2 / 5, 3 / 2            # a thin hollow sphere, I = 2/3 m r^2
ROLL_HOP_M, STEP_S, NODE_S = 0.02, 0.004, 0.05
ROLL_VZ = float(np.sqrt(2 * GRAVITY * ROLL_HOP_M))
# the fit and the contacts, chosen against the goal clip's tracking
END, PRIOR, SPIN_PRIOR, SPIN_M, SOLID, CLEAR_M = 30.0, 0.2, 0.3, 0.25, 100.0, 0.01
SPEED_MAX = 45.0
ROLL_Z_M, AIRBORNE_M, LANDED, LEAVE_S, SWING_FRAMES = 0.3, 0.8, 20.0, 0.6, 3
SPREAD_S, SPAN_S, TOUCH_MPS, CHANGE_MPS, SLAB_M, HELD_S = 0.2, 0.3, 1.0, 4.0, 0.15, 0.4
FAN_RAD, WAYS = np.pi / 12, 16


def drag_coefficient(speed: np.ndarray | float) -> np.ndarray:
    """A football's drag coefficient at `speed` (m/s), with no spin: CD_SLOW below the drag
    crisis, CD_FAST above it."""
    return CD_FAST + (CD_SLOW - CD_FAST) / (1 + np.exp((np.asarray(speed, float) - CRISIS_AT_MPS)
                                                       / CRISIS_MPS))


@dataclass(frozen=True)
class Flight:
    """One trajectory of the ball's centre, in closed form: cubic pieces between its nodes.

    t      (K,) the nodes' times, seconds from the flight's start, increasing
    p      (K, 3) the ball's centre at each, metres
    v_in   (K, 3) its velocity arriving at each node, and `v_out` leaving it: the same but at a
           bounce, whose node lies on the turf at the bounce's own instant
    spin   (2,) the rim's speed across the turf as the flight ends, the ball's own where it
           rolls: what a flight off the same ball starts with (`fly`); None where not kept
    """

    t: np.ndarray
    p: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray
    spin: np.ndarray | None = None

    @property
    def bounces(self) -> np.ndarray:
        """The nodes that are a bounce, the landing that starts a roll included: the ball comes
        down onto the node and does not leave it downwards."""
        inside = np.arange(len(self.t))[1:-1]
        return inside[(self.v_in[inside, 2] < 0) & (self.v_out[inside, 2] >= 0)]

    def _pieces(self, times: np.ndarray) -> tuple[np.ndarray, ...]:
        i = np.clip(np.searchsorted(self.t, times, side="right") - 1, 0, len(self.t) - 2)
        h = (self.t[i + 1] - self.t[i])[:, None]
        u = (np.clip(times, self.t[0], self.t[-1]) - self.t[i])[:, None] / h
        return i, h, u

    def at(self, times: np.ndarray | float) -> np.ndarray:
        """(n, 3) the ball's centre at `times` (s), held at the flight's ends outside it."""
        i, h, u = self._pieces(np.atleast_1d(np.asarray(times, float)))
        return ((2 * u ** 3 - 3 * u ** 2 + 1) * self.p[i] + (u ** 3 - 2 * u ** 2 + u) * h
                * self.v_out[i] + (3 * u ** 2 - 2 * u ** 3) * self.p[i + 1]
                + (u ** 3 - u ** 2) * h * self.v_in[i + 1])

    def velocity(self, times: np.ndarray | float) -> np.ndarray:
        """(n, 3) its velocity at `times` (s): leaving a bounce, on its instant."""
        i, h, u = self._pieces(np.atleast_1d(np.asarray(times, float)))
        return ((6 * u ** 2 - 6 * u) / h * (self.p[i] - self.p[i + 1])
                + (3 * u ** 2 - 4 * u + 1) * self.v_out[i]
                + (3 * u ** 2 - 2 * u) * self.v_in[i + 1])


def _norm(x: np.ndarray, keepdims: bool = False) -> np.ndarray:
    """`np.linalg.norm(x, axis=-1)` of a real array in its own arithmetic, the square root of the
    sum of the squares along the last axis, without the checks it makes on every call, which
    cost the flight's simulation more than the arithmetic does at each of its steps."""
    return np.sqrt(np.add.reduce(x * x, axis=-1, keepdims=keepdims))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`np.cross(a, b)` of two arrays of 3-vectors (..., 3) in its own products and differences,
    a1 b2 - a2 b1 and so round, without the axes it moves and the types it checks on every
    call."""
    ahead, behind = [1, 2, 0], [2, 0, 1]
    return a[..., ahead] * b[..., behind] - a[..., behind] * b[..., ahead]


def _air(v: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """(C, 3) the acceleration of C balls in the air at velocities `v`: gravity, drag against the
    velocity and the lift `lift` (C, 3), a coefficient times the spin's axis, across it."""
    speed = _norm(v, keepdims=True)
    a = AERO * speed * (_cross(lift, v) - drag_coefficient(speed) * v)
    a[:, 2] -= GRAVITY
    return a


def _rub(across: np.ndarray, spin: np.ndarray, most: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray]:
    """(C, 2) what friction takes off the velocity `across` the turf (C, 2) of balls whose rim
    moves at `spin` (C, 2), and the rim's speed after it. It takes at most `most` (C,) and no
    more than SLIP_SHARE of the slip, where the ball rolls. A rim that runs ahead of its ball
    would push it on; here the turf never gives speed back, so that ball keeps its speed and its
    rim falls in with it."""
    slip = across - spin
    size = _norm(slip)
    took = slip * (np.minimum(most, SLIP_SHARE * size) / np.maximum(size, 1e-12))[:, None]
    ahead = (slip * across).sum(-1) <= 0
    took[ahead] = 0.0
    return took, np.where(ahead[:, None], across, spin + SPIN_GAIN * took)


def _march(p: np.ndarray, v: np.ndarray, lift: np.ndarray, pitch: np.ndarray, n: int, h: float,
           spin: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, list[tuple], np.ndarray]:
    """C balls from centres `p` (C, 3) and velocities `v` (C, 3), n steps of h seconds: their
    centres and velocities at every step, (C, n + 1, 3) each, the first ball's bounces as
    (time, centre, velocity arriving, velocity leaving), and each rim's speed across the turf at
    the end, (C, 2). `lift` is (C, 3), `pitch` (C, 3) each ball's restitution, rolling
    deceleration and friction, and `spin` (2,) or (C, 2) the rims' speed the balls came to
    their contact with, none by default, a ball struck at rest: a rim starts with the part of
    it along the way its ball leaves, and no faster than the ball, since a ball let through
    rolls on and one struck back or across leaves as a struck ball does. In the air a ball
    takes a Runge-Kutta step; one that would end under the turf bounces where the step crosses
    it, losing height by the restitution and speed across the turf to the friction, which spins
    it; on the turf it slides under that friction until its rim keeps up with it, and then
    rolls."""
    p, v = np.array(p, float), np.array(v, float)
    rest, roll, mu = pitch.T
    # the rim's speed across the turf: equal to v, the ball rolls
    speed = _norm(v[:, :2], keepdims=True)
    way = v[:, :2] / np.maximum(speed, 1e-12)
    rim = (np.zeros((len(p), 2)) if spin is None else
           way * np.clip((way * np.asarray(spin, float)).sum(1, keepdims=True), 0, speed))
    air = (p[:, 2] > BALL_RADIUS_M + 1e-9) | (v[:, 2] > ROLL_VZ)
    p[~air, 2], v[~air, 2] = BALL_RADIUS_M, 0.0
    centres, velocities = np.empty((len(p), n + 1, 3)), np.empty((len(p), n + 1, 3))
    centres[:, 0], velocities[:, 0], hits = p, v, []
    # the height and the climb of a ball on the turf, a column each
    level, flat = np.full((len(p), 1), BALL_RADIUS_M), np.zeros((len(p), 1))
    for i in range(n):
        k1 = _air(v, lift)
        k2 = _air(v + h / 2 * k1, lift)
        k3 = _air(v + h / 2 * k2, lift)
        k4 = _air(v + h * k3, lift)
        p_air, v_air = p + h * v + h * h / 6 * (k1 + k2 + k3), v + h / 6 * (k1 + 2 * (k2 + k3) + k4)

        across = v[:, :2]
        took, turned = _rub(across, rim, mu * GRAVITY * h)
        rolling = _norm(across - took - turned) < 1e-9
        speed = _norm(across, keepdims=True)
        slowed = across - took - AERO * drag_coefficient(speed) * speed * across * h
        size = _norm(slowed, keepdims=True)
        slowed = np.where(rolling[:, None], slowed * np.maximum(1 - roll[:, None] * h
                                                                / np.maximum(size, 1e-12), 0),
                          slowed)
        turned = np.where(rolling[:, None], slowed, turned)
        p_turf = np.concatenate([p[:, :2] + h / 2 * (across + slowed), level], axis=1)
        v_turf = np.concatenate([slowed, flat], axis=1)

        land = air & (p_air[:, 2] < BALL_RADIUS_M)
        if land.any():
            # where the step crosses the turf, read on the straight line between its two ends
            f = ((p[land, 2] - BALL_RADIUS_M) / (p[land, 2] - p_air[land, 2]))[:, None]
            at, came = p[land] + f * (p_air[land] - p[land]), v[land] + f * (v_air[land] - v[land])
            up = -rest[land] * came[:, 2]
            took, rim[land] = _rub(came[:, :2], rim[land],
                                   mu[land] * (1 + rest[land]) * -came[:, 2])
            left = np.c_[came[:, :2] - took, np.where(up < ROLL_VZ, 0.0, up)]
            dt = (1 - f) * h
            p_air[land] = at + left * dt - np.c_[0, 0, GRAVITY / 2] * dt * dt * (left[:, 2:] > 0)
            v_air[land] = left - np.c_[0, 0, GRAVITY] * dt * (left[:, 2:] > 0)
            p_air[land, 2] = np.maximum(p_air[land, 2], BALL_RADIUS_M)
            if land[0]:
                hits.append((float((i + f[0, 0]) * h), at[0].copy(), came[0].copy(),
                             left[0].copy()))
            air[land] = up >= ROLL_VZ
        flying = air | land
        p, v = np.where(flying[:, None], p_air, p_turf), np.where(flying[:, None], v_air, v_turf)
        rim = np.where(flying[:, None], rim, turned)
        centres[:, i + 1], velocities[:, i + 1] = p, v
    return centres, velocities, hits, rim


def _lift(heading: np.ndarray, side: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """(C, 3) the lift vectors of C flights: `side` (C,) about the vertical, which bends the path
    across the turf, and `lift` (C,) about the level axis across `heading` (C, 2), which holds
    the ball up (positive) or brings it down."""
    level = heading / np.maximum(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-12)
    return np.c_[lift * level[:, 1], -lift * level[:, 0], side]


def _steps(duration: float) -> tuple[int, float]:
    n = max(int(np.ceil(duration / STEP_S)), 1)
    return n, duration / n


def fly(start: np.ndarray, velocity: np.ndarray, duration: float, side: float = 0.0,
        lift: float = 0.0, pitch: tuple[float, float, float] = PITCH,
        spin: np.ndarray | None = None) -> Flight:
    """The flight of a ball that leaves `start` (3,) at `velocity` (3,), for `duration` seconds:
    through the air with `side` and `lift` as its spin's coefficients, each within LIFT_MAX,
    off the turf and along it, on a pitch of restitution, rolling deceleration (m/s^2) and
    friction `pitch`. `spin` (2,) is the rim's speed across the turf it came to that contact
    with, none by default: a ball struck at rest slides before it rolls, one whose rim already
    runs at its own speed, a rolling ball a touch lets through, rolls on, and it keeps only the
    part of that speed along the way it leaves (`_march`)."""
    n, h = _steps(duration)
    v = np.asarray(velocity, float)[None]
    centres, velocities, hits, rim = _march(
        np.asarray(start, float)[None], v, _lift(v[:, :2], np.array([side]), np.array([lift])),
        np.asarray(pitch, float)[None], n, h, spin)
    every = max(round(NODE_S / h), 1)
    keep = np.unique(np.r_[np.arange(0, n + 1, every), n])
    nodes = [(k * h, centres[0, k], velocities[0, k], velocities[0, k]) for k in keep]
    # a bounce on a step's own instant replaces that step's node
    nodes = [node for node in nodes if all(abs(node[0] - hit[0]) > 1e-9 for hit in hits)] + hits
    nodes.sort(key=lambda node: node[0])
    return Flight(*(np.array([node[k] for node in nodes]) for k in range(4)), spin=rim[0])


def _differenced(run: Callable[[np.ndarray], np.ndarray], hi: np.ndarray
                 ) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """The residuals and their jacobian at a point, as least_squares asks for them, from `run`,
    the residuals (C, R) of C points (C, n) flown side by side: forward differences of one step
    a value, taken away from `hi`. Each point is flown with its moved copies, and the solver asks
    for the jacobian only where it accepts the last point it asked about, so that jacobian is
    already flown; a row of `_march` comes out the same to the bit whatever flies beside it."""
    last: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def moved(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step = np.where(z + 1e-4 > hi, -1e-4, 1e-4)
        return np.r_[z[None], z + np.diag(step)], step

    def fun(z: np.ndarray) -> np.ndarray:
        rows, step = moved(z)
        last.clear()
        last[z.tobytes()] = (run(rows), step)
        return last[z.tobytes()][0][0].copy()

    def jacobian(z: np.ndarray) -> np.ndarray:
        if z.tobytes() not in last:
            rows, step = moved(z)
            last[z.tobytes()] = (run(rows), step)
        r, step = last[z.tobytes()]
        return ((r[1:] - r[0]) / step[:, None]).T

    return fun, jacobian


def _gaps(centres: np.ndarray, body: np.ndarray, tree: cKDTree) -> np.ndarray:
    """(C,) how near each of `centres` (C, 3) comes to the points of `body` (M, 3), wherever a
    radius and CLEAR_M make a difference, and inf beyond it: the nearest of the points `tree`, the
    body's own k-d tree, finds within that reach of the centre, a little more for the tree's own
    rounding. A point further away leaves a ball there clear, so no fit term reads it, and the
    nearest of the rest is the very number all the points give; a centre that is not finite
    reads every point."""
    reach = (BALL_RADIUS_M + CLEAR_M) * (1 + 1e-6)
    gap = np.full(len(centres), np.inf)
    for c, near in enumerate(tree.query_ball_point(np.nan_to_num(centres), reach)):
        if not np.isfinite(centres[c]).all():
            gap[c] = _norm(centres[c] - body).min()
        elif near:
            gap[c] = _norm(centres[c] - body[near]).min()
    return gap


def _samples(centres: np.ndarray, t: np.ndarray, h: float) -> np.ndarray:
    """(C, n, 3) the centres (C, steps + 1, 3) read at times `t`, between two steps on a line."""
    at = np.clip(t / h, 0, centres.shape[1] - 1)
    i = np.minimum(at.astype(int), centres.shape[1] - 2)
    u = (at - i)[None, :, None]
    return (1 - u) * centres[:, i] + u * centres[:, i + 1]


def fit(t: np.ndarray, track: np.ndarray, arrive: bool = True,
        bodies: list[np.ndarray] | None = None, spin: np.ndarray | None = None) -> Flight:
    """The flight nearest the tracking between two contacts.

    t        (n,) the times of the samples, seconds, from 0 at the contact the flight leaves
    track    (n, 3) the tracking's ball at them, moved so that it starts on that contact, and
             with `arrive` ends on the next one: the flight leaves track[0], and with `arrive`
             it is at track[-1] on t[-1]
    arrive   False where the stretch ends with no contact, at the edge of what is drawn
    bodies   per sample, the points (M, 3) of the bodies around the ball there, which the flight
             keeps a radius and CLEAR_M away from: a ball goes round a body, never through it
    spin     (2,) the rim's speed across the turf the ball came to its contact with, what the
             flight that brought it there ended with (`Flight.spin`): a contact moves the
             ball's centre and leaves the part of its spin that goes the way it leaves, so a
             ball that came rolling and is let through rolls on, and does not leave faster
             than it came to make up for a slide. None by default, a ball struck at rest

    Least squares on the samples, the launch velocity free and the pitch's restitution, rolling
    deceleration and friction held near PITCH inside their ranges; a flight is never on the turf
    where the tracking has the ball clearly up, nor clearly up where the tracking has it on the
    turf, where a path that bends would else be followed by a lofted ball's spin. The launch is
    searched first over a grid of speeds, climbs and restitutions, since the count of bounces
    makes the squares uneven, and then refined. The simplest model that follows the tracking is
    kept, since Grad et al. 2026 find the model with spin best on exact 3D positions only, and
    second on noisy detections: a stretch the tracking keeps under ROLL_Z_M stays on the turf,
    and the spin's two coefficients are freed only for a ball in the air that the tracking keeps
    SPIN_M to the side of the flight without them. With `arrive`, what the fit leaves short of
    the contact is spread along the flight, across the turf over all of it and in height from
    its last bounce on, so every bounce stays on the turf. A flight that still enters a body is
    fitted again with the bodies weighing ten and a hundred times more."""
    t, track = np.asarray(t, float), np.asarray(track, float)
    n, h = _steps(float(t[-1]))
    span = track[-1] - track[0]
    if arrive:
        heading = span[:2]
    else:
        early = track[min(len(t) - 1, 3)] - track[0]
        heading = early[:2] if np.linalg.norm(early[:2]) > 1e-6 else span[:2]
    way = heading / max(np.linalg.norm(heading), 1e-9)
    pace = np.linalg.norm(span[:2]) / t[-1]
    grounded = track[0, 2] <= BALL_RADIUS_M + 0.03
    lo = np.r_[-SPEED_MAX, -SPEED_MAX, 0.0 if grounded else -SPEED_MAX, -LIFT_MAX, -LIFT_MAX,
               RESTITUTION[0], ROLL_MPS2[0], FRICTION[0]]
    hi = np.r_[SPEED_MAX, SPEED_MAX, SPEED_MAX, LIFT_MAX, LIFT_MAX, RESTITUTION[1], ROLL_MPS2[1],
               FRICTION[1]]
    width, hold = hi[5:] - lo[5:], np.sqrt(len(t))
    high, on_turf = np.maximum(track[:, 2] - AIRBORNE_M, 0), track[:, 2] < ROLL_Z_M
    solid, solidity = [(k, b) for k, b in enumerate(bodies or ()) if len(b)], [SOLID]
    trees = [cKDTree(b) for _, b in solid]

    def residuals(x: np.ndarray, clear: bool = True) -> np.ndarray:
        """(C, R) each candidate's residuals: its samples off the tracking, its end off the
        contact, its landings where the tracking is up and its rises where the tracking is on
        the turf, how far it enters a body (with `clear`) and its pitch and spin off where they
        start."""
        start = np.tile(track[0], (len(x), 1))
        centres, _, _, _ = _march(start, x[:, :3], _lift(x[:, :2], x[:, 3], x[:, 4]), x[:, 5:],
                                  n, h, spin)
        at = _samples(centres, t, h)
        off = at - track
        end = END * off[:, -1] if arrive else np.zeros((len(x), 3))
        down = np.maximum(1 - (at[..., 2] - BALL_RADIUS_M) / AIRBORNE_M, 0)
        risen = on_turf * np.maximum(at[..., 2] - AIRBORNE_M, 0)
        inside = np.zeros((len(x), len(solid)))
        for j, (k, body) in enumerate(solid if clear else ()):
            gap = _gaps(at[:, k], body, trees[j])
            inside[:, j] = solidity[0] * np.maximum(BALL_RADIUS_M + CLEAR_M - gap, 0)
        return np.c_[off.reshape(len(x), -1), end, LANDED * high * down, LANDED * risen, inside,
                     hold * PRIOR * (x[:, 5:] - PITCH) / width, hold * SPIN_PRIOR * x[:, 3:5]]

    def solve(climbs: np.ndarray, spun: bool, x: np.ndarray | None = None
              ) -> tuple[np.ndarray, float]:
        """The best launch of a grid of speeds, `climbs` and restitutions, or `x`, refined with
        its spin free or not."""
        if x is None:
            speeds = np.maximum(pace, 0.5) * np.array([1.0, 1.15, 1.3, 1.5, 1.75, 2.0])
            s, c, e = (a.ravel() for a in np.meshgrid(speeds, climbs, np.linspace(
                *RESTITUTION, 3), indexing="ij"))
            grid = np.c_[s[:, None] * way, c, np.zeros((len(s), 2)), e,
                         np.tile(PITCH[1:], (len(s), 1))]
            x = grid[np.square(residuals(grid, clear=False)).sum(1).argmin()]
        free = np.array([True, True, not (grounded and x[2] == 0), spun, spun, True, True, True])

        def full(z: np.ndarray) -> np.ndarray:
            out = np.tile(x, (len(z), 1))
            out[:, free] = z
            return out

        fun, jacobian = _differenced(lambda z: residuals(full(z)), hi[free])
        best = least_squares(fun, np.clip(x[free], lo[free], hi[free]), jac=jacobian,
                             bounds=(lo[free], hi[free]), max_nfev=60)
        return full(best.x[None])[0], float(2 * best.cost)

    def off_the_path(x: np.ndarray) -> float:
        """How far the tracking lies to either side of the flight's way, root mean square: what
        a spin can bend the flight onto, where being ahead or behind along it is not."""
        off = residuals(x[None])[0, :3 * len(t)].reshape(-1, 3)
        return float(np.sqrt(np.square(off[:, 0] * way[1] - off[:, 1] * way[0]).mean()))

    # the simplest model first: a ball the tracking keeps on the turf slides and rolls along it,
    # and one in the air takes a spin only where its path bends
    low = grounded and track[:, 2].max() < ROLL_Z_M
    climbs = np.linspace(0, 20, 21) if grounded else np.r_[0.0, np.linspace(-10, 20, 31)]

    def flown() -> Flight:
        """The best flight at the bodies' present weight, what it leaves short of the contact
        spread along it."""
        x, cost = solve(climbs[:1] if low else climbs, False)
        if not low and off_the_path(x) > SPIN_M:
            spun, spun_cost = solve(climbs, True, x)
            if spun_cost < cost:
                x = spun
        flight = fly(track[0], x[:3], float(t[-1]), x[3], x[4], tuple(x[5:]), spin)
        if not arrive:
            return flight
        short = track[-1] - flight.p[-1]
        share = (flight.t / flight.t[-1])[:, None]
        last = flight.bounces[-1] if len(flight.bounces) else 0
        rise = np.clip((flight.t - flight.t[last]) / max(flight.t[-1] - flight.t[last], 1e-9),
                       0, 1)
        moved = flight.p + np.c_[share * short[:2], rise * short[2]]
        drift = np.r_[short[:2] / flight.t[-1], 0.0]
        climb = np.c_[np.zeros((len(share), 2)), short[2] / max(
            flight.t[-1] - flight.t[last], 1e-9) * (np.arange(len(share)) >= last)]
        after = climb.copy()
        after[-1] = 0.0
        # the rim moves with the centre, so what the ball still slips by is the flight's own
        return Flight(flight.t, moved, flight.v_in + drift + climb * (
            np.arange(len(share)) > last)[:, None], flight.v_out + drift + after,
            flight.spin + drift[:2])

    # a body is a weight in the squares, which a flight can still enter where the tracking runs
    # through it: the weight grows until its samples keep half of CLEAR_M off every one
    for solidity[0] in (SOLID, 10 * SOLID, 100 * SOLID):
        flight = flown()
        if all(np.linalg.norm(body - flight.at(t[k])[0], axis=1).min()
               >= BALL_RADIUS_M + CLEAR_M / 2 for k, body in solid):
            break
    return flight


def _sides(track: np.ndarray, fps: float) -> tuple[np.ndarray, ...]:
    """The ball either side of every frame, clear of what a contact on that frame spreads: where
    the SPAN_S that end SPREAD_S before the frame bring it on that frame and at what velocity,
    (T, 3) each, and the same from the SPAN_S that start SPREAD_S after it. A side is a straight
    line through its samples, in height too, since the tracking's height between two touches is
    no free fall; NaN where the track has no room for it."""
    skip, span, n = round(SPREAD_S * fps), round(SPAN_S * fps), len(track)
    out = [np.full((n, 3), np.nan) for _ in range(4)]
    if n < 2 * (skip + span) + 1:
        return tuple(out)
    k = np.arange(span + 1) - span / 2
    windows = np.lib.stride_tricks.sliding_window_view(track, span + 1, axis=0)
    mean, slope = windows.mean(-1), windows @ (k / (k @ k) * fps)      # at each window's middle
    f = np.arange(skip + span, n - skip - span)
    for side, (first, t) in enumerate(((f - skip - span, (skip + span / 2) / fps),
                                       (f + skip, -(skip + span / 2) / fps))):
        out[2 * side][f], out[2 * side + 1][f] = mean[first] + slope[first] * t, slope[first]
    return tuple(out)


def changes(track: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """What a touch does to the tracked ball `track` (T, 3) at `fps`, on every frame, in m/s: how
    much its velocity across the turf gains or turns, and how much its fall is turned upwards
    where the ball is off the turf. A free ball slows along its own way, in the air and on the
    turf, so that part of the change is left out; a reception that only stops the ball shows in
    neither. Both are 0 where the track has no room either side of the frame, and the second is
    a bounce's too, which its height tells from a touch."""
    _, before, _, after = _sides(track, fps)
    own = np.nan_to_num(impulse(before, after))
    return (np.linalg.norm(own[:, :2], axis=1),
            np.where(track[:, 2] >= ROLL_Z_M, np.maximum(own[:, 2], 0), 0.0))


def impulse(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """(..., 3) what of a ball's change of velocity from `before` to `after` (..., 3), m/s, is a
    touch's: the change less the slowing along its own way across the turf that a free ball
    does. That slowing is the turf's and the air's, at most what FRICTION's most takes in the
    time between the two velocities (`_sides`), and never more than the speed the ball had, so a
    ball stopped dead from a sprint or sent back the way it came keeps what no turf explains."""
    dv = after - before
    speed = np.linalg.norm(before[..., :2], axis=-1, keepdims=True)
    way = before[..., :2] / np.maximum(speed, 1e-9)
    most = np.minimum(speed, FRICTION[1] * GRAVITY * (2 * SPREAD_S + SPAN_S))
    free = np.clip((dv[..., :2] * way).sum(-1, keepdims=True), -most, 0)
    return dv - np.concatenate([free * way, np.zeros_like(free)], -1)


def peaks(signal: np.ndarray, least: float) -> np.ndarray:
    """The frames where `signal` (T,) peaks at `least` or more: the first frame of each level
    stretch it comes up to and then falls from. One it goes on rising from is on its way up."""
    first = np.flatnonzero(np.r_[True, np.diff(signal) != 0][:len(signal)])
    level = np.r_[-np.inf, signal[first], -np.inf]
    return first[(level[1:-1] >= least) & (level[1:-1] > level[:-2]) & (level[1:-1] > level[2:])]


def contact(track: np.ndarray, frame: int, fps: float
            ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """The contact the tracking spreads round `frame` of `track` (T, 3): its time in frames, where
    the ball as it came and the ball as it left pass closest within SPREAD_S of the frame; the
    ball's centre there (3,); and its velocity before and after (3,), m/s. The tracking places a
    touch within a few frames, since it fills in a ball it loses among the players, so the time
    says less than the velocities do. They are NaN where the track has no room either side of
    the frame, and the contact is then the frame's own sample."""
    p0, v0, p1, v1 = (x[frame] for x in _sides(track, fps))
    if not (np.isfinite(v0).all() and np.isfinite(v1).all()):
        return float(frame), np.array(track[frame], float), v0, v1
    dv, gap = v1 - v0, p1 - p0
    t = float(np.clip(-(gap @ dv) / max(dv @ dv, 1e-9), -SPREAD_S, SPREAD_S))
    return frame + t * fps, (p0 + v0 * t + p1 + v1 * t) / 2, v0, v1


def aloft(track: np.ndarray, frame: int, fps: float) -> bool:
    """Whether the ball of `track` (T, 3) is clearly up through a contact round `frame`: over
    AIRBORNE_M on every sample within SPREAD_S of it. A bounce comes down to the turf there, and
    the height `contact` reads does not tell it from a touch in the air, two straight lines
    crossing over the foot of a ball's fall."""
    skip = round(SPREAD_S * fps)
    return bool(track[max(frame - skip, 0):frame + skip + 1, 2].min() >= AIRBORNE_M)


def push(before: np.ndarray, after: np.ndarray, flat: bool = False) -> np.ndarray | None:
    """(3,) the unit way a touch pushed a ball that came at `before` (3,) and left at `after`
    (3,), across the turf alone with `flat`: along what of the change is the touch's
    (`impulse`), or along the whole change where a touch that only slowed the ball leaves no
    more to read. None where the change is under TOUCH_MPS or not known."""
    keep = np.array([1.0, 1.0, 0.0 if flat else 1.0])
    for change in (impulse(before, after) * keep, (after - before) * keep):
        size = np.linalg.norm(change)
        if np.isfinite(size) and size >= TOUCH_MPS:
            return change / size
    return None


def level(points: np.ndarray, height: float) -> np.ndarray:
    """(3,) where a ball at `height` meets a body, `points` (M, 3): of the points within SLAB_M
    of that height, held between the body's lowest and its highest, the one nearest their
    middle. A ball the tracking has over a head meets the crown; `against` sits it there."""
    at = np.clip(height, points[:, 2].min(), points[:, 2].max())
    near = points[np.abs(points[:, 2] - at) <= SLAB_M]
    return near[np.linalg.norm(near - near.mean(0), axis=1).argmin()]


def held(z: np.ndarray, fps: float) -> bool:
    """Whether a ball is carried between two touches of one player, from its tracked height `z`
    (T,) between them: it never comes down to the turf, and it stays up HELD_S longer than a
    ball thrown to its highest point and falling back would."""
    return bool(len(z) and z.min() >= ROLL_Z_M
                and len(z) / fps > 2 * np.sqrt(2 * z.max() / GRAVITY) + HELD_S)


def let_fall(z: np.ndarray, alone: np.ndarray, fps: float) -> np.ndarray:
    """(P,) the heights `z` of a ball at `fps` with what hangs in the air let fall: on a stretch
    of HELD_S or more where `alone` (P,), no one near it, says the ball is on its own, over
    ROLL_Z_M and not falling as gravity asks, it falls from where it is, bouncing on the turf at
    PITCH's restitution, until the stretch ends, and what it is then under or over the tracking is
    taken back over SPREAD_S. With play stopped the tracking fills in a ball the picture lost,
    which drifts a metre or two up for seconds."""
    z, n = np.array(z, float), len(z)
    if n < 3:
        return z
    climb = np.gradient(z) * fps
    hangs = alone & (z > ROLL_Z_M) & (np.abs(np.gradient(climb) * fps + GRAVITY) > GRAVITY / 2)
    edges = np.flatnonzero(np.diff(np.r_[0, hangs.astype(int), 0]))
    out, back = z.copy(), round(SPREAD_S * fps)
    for a, b in edges.reshape(-1, 2):
        if b - a < HELD_S * fps:
            continue
        # it goes on falling, rolling or lying there as long as no one comes for it
        while b < n and alone[b]:
            b += 1
        # it starts at the tracking's own climb, within bounds set by eye, since a lost ball jumps
        h, v = z[a], float(np.clip(climb[a], -8.0, 2.0))
        for k in range(a, b):
            out[k] = h
            h, v = h + v / fps - GRAVITY / (2 * fps ** 2), v - GRAVITY / fps
            if h < BALL_RADIUS_M:
                h, v = BALL_RADIUS_M, -PITCH[0] * v if -PITCH[0] * v > ROLL_VZ else 0.0
        for k in range(b, min(b + back, n)):
            out[k] = z[k] + (out[b - 1] - z[b - 1]) * (1 - (k - b + 1) / (back + 1))
    return out


def leaving(ball: np.ndarray, frame: int, fps: float) -> tuple[np.ndarray, float]:
    """The way a ball kicked at `frame` leaves across the turf, a unit vector (2,), and its speed
    (m/s): its velocity where it is fastest within LEAVE_S after the kick. `ball` (T, 3) is the
    tracking at `fps`, which takes several frames to bring a kicked ball up to speed, so the
    frame after the kick does not hold the kick yet."""
    step = np.diff(ball[:, :2], axis=0) * fps
    after = step[min(frame, len(step) - 1):frame + max(round(LEAVE_S * fps), 1)]
    out = after[np.linalg.norm(after, axis=1).argmax()]
    return out / max(np.linalg.norm(out), 1e-9), float(np.linalg.norm(out))


def strike(feet: np.ndarray, way: np.ndarray, centre: int, search: int, fps: float
           ) -> tuple[int, int, float]:
    """The frame and the foot of a kick, and the boot's speed along it (m/s): of the frames within
    `search` of `centre` and the feet `feet` (P, F, 3), a point of each boot per frame at `fps`,
    the pair where the boot moves fastest along `way` (2,), the way the ball leaves. A runner's
    stride swings a boot as fast as a kick does, and the boot nearest the tracked ball at a kick
    can be the standing foot's, so neither a boot's speed nor its distance finds a kick: its
    speed the way the ball leaves does."""
    along = (np.gradient(feet[..., :2], axis=0) * fps) @ way
    frames = np.arange(max(centre - search, 0), min(centre + search, len(feet) - 1) + 1)
    k, foot = np.unravel_index(along[frames].argmax(), along[frames].shape)
    return int(frames[k]), int(foot), float(along[frames[k], foot])


def against(points: np.ndarray, base: np.ndarray, toward: np.ndarray,
            others: np.ndarray | None = None, on: np.ndarray | None = None) -> np.ndarray:
    """(3,) the centre of a ball that sits against a body on its side `toward` (3,), a unit
    vector: on the line from `base` (3,), a point inside the part it sits on, along `toward`, the
    first centre that leaves every one of the body's `points` (M, 3) a radius and CLEAR_M away
    or more, the margin for the surface between two points. Each point bars a stretch of the
    line, and the ball sits where the stretches that reach back to the base end: it meets the
    body, is never inside it or inside another part of it that stands against it, the other
    boot say, and is not carried past a part further along. `others` (K, 3) are the bodies
    beside that one, which the ball is set neither inside nor past, and `on` (L, 3) the part it
    has to end against, a boot whose own calf leans over it say, within half of CLEAR_M of
    touching: where its seat is not clear of the first or not on the second, `toward` turns
    about the vertical, FAN_RAD at a time to either side, to the first way whose seat is, and
    with none the ball sits on the side asked."""
    def seat(way: np.ndarray) -> np.ndarray:
        from_base = points - base
        along = from_base @ way
        off = np.square(from_base).sum(1) - along ** 2
        near = off < (BALL_RADIUS_M + CLEAR_M) ** 2
        reach = np.sqrt((BALL_RADIUS_M + CLEAR_M) ** 2 - off[near])
        lo, hi, at = along[near] - reach, along[near] + reach, 0.0
        for i in np.argsort(lo):
            if lo[i] > at:
                break
            at = max(at, hi[i])
        return base + at * way

    touching = BALL_RADIUS_M + CLEAR_M
    half = round(np.pi / FAN_RAD)
    for turn in (0.0, *(side * k * FAN_RAD for k in range(1, half + 1) for side in (1, -1))):
        c, s = np.cos(turn), np.sin(turn)
        centre = seat(np.array([c * toward[0] - s * toward[1], s * toward[0] + c * toward[1],
                                toward[2]]))
        clear = (others is None or not len(others)
                 or np.linalg.norm(others - centre, axis=1).min() >= touching - 1e-9)
        if clear and (on is None
                      or np.linalg.norm(on - centre, axis=1).min() <= touching + CLEAR_M / 2):
            return centre
    return seat(toward)


def aside(points: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """(2,) the least shift across the turf that takes a ball's centre `centre` (3,) a radius
    and CLEAR_M clear of `points` (M, 3), of WAYS level directions: along each, where `against`
    first leaves them. No shift where it is clear already. A centre inside a limb comes out on the
    side it lies nearest, where a push away from its nearest point drives it further in."""
    turns = 2 * np.pi * np.arange(WAYS) / WAYS
    moves = [against(points, centre, np.array([np.cos(a), np.sin(a), 0.0]))[:2] - centre[:2]
             for a in turns]
    return min(moves, key=np.linalg.norm)


def carry_touches(boots: np.ndarray, tracked: np.ndarray, rises: np.ndarray, first: int,
                  last: int, taken: list[int]) -> list[int]:
    """The frames of the touches inside one carry, from `first` to `last`, which the events do
    not list: the end of a forward swing of the carrier's boot, the most it reaches ahead along
    the run within SWING_FRAMES either side, with the tracked ball speeding up (`rises`, a flag
    per frame) within SWING_FRAMES of it, and at least SWING_FRAMES from every touch `taken`.
    `boots` (P, M, 3) are the carrier's boots and `tracked` (P, 2) his tracked point. The body
    and the tracking each give a touch within their noise; the swing and the rise together
    place it."""
    run = np.gradient(tracked, axis=0)
    heading = run / np.maximum(np.linalg.norm(run, axis=1, keepdims=True), 1e-9)
    reach = ((boots[..., :2] - tracked[:, None]) * heading[:, None]).sum(-1).max(1)
    found: list[int] = []
    for c in range(max(first, SWING_FRAMES), min(last, len(reach) - 1 - SWING_FRAMES) + 1):
        near = slice(c - SWING_FRAMES, c + SWING_FRAMES + 1)
        if (reach[c] == reach[near].max() and rises[near].any()
                and all(abs(c - k) >= SWING_FRAMES for k in (*taken, *found))):
            found.append(c)
    return found
