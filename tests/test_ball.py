"""ball.py: the flight, the bounce, the slide and the roll as physics has them, the closed form
against its own simulation, the fit between two contacts, and the contacts read off a body."""
import numpy as np
import pytest

from trackviz import ball
from trackviz.offside import BALL_RADIUS_M

R = BALL_RADIUS_M


def _energy(v: np.ndarray, p: np.ndarray) -> np.ndarray:
    return 0.5 * np.square(v).sum(1) + ball.GRAVITY * p[:, 2]


def _along_the_nodes(f: ball.Flight, value) -> np.ndarray:
    """`value` leaving each node and arriving at the next, in the order the ball lives them."""
    return np.c_[value(f.v_out, f.p)[:-1], value(f.v_in, f.p)[1:]].ravel()


def test_the_pitchs_ranges_are_fifas_tests_worked_out():
    """Recomputed by hand: a rebound to 0.45 and 1.15 m from 2 m, and a hollow sphere off a 1 m
    ramp (v^2 = 1.2 g h = 11.772) stopping in 15 and 3 m."""
    assert ball.RESTITUTION == pytest.approx((0.4743, 0.7583), abs=1e-4)
    assert ball.ROLL_MPS2 == pytest.approx((0.3924, 1.9620), abs=1e-4)
    assert ball.AERO == pytest.approx(0.05307, abs=1e-5)


def test_the_drag_coefficient_falls_through_the_drag_crisis():
    cd = ball.drag_coefficient(np.array([4.0, 10.0, 12.5, 15.0, 25.0]))
    assert cd[0] == pytest.approx(ball.CD_SLOW, abs=1e-3)
    assert cd[-1] == pytest.approx(ball.CD_FAST, abs=1e-3)
    assert cd[2] == pytest.approx((ball.CD_SLOW + ball.CD_FAST) / 2) and (np.diff(cd) < 0).all()


def test_a_ball_nothing_touches_never_gains_energy_whatever_its_spin():
    """Lift is across the velocity and does no work, drag and the turf only take: through three
    seconds of flight, bounces, slide and roll, the ball's energy never rises."""
    f = ball.fly([0, 0, 1.5], [18, 3, 6], 3.0, side=0.3, lift=-0.2)
    energy = _along_the_nodes(f, _energy)
    assert len(f.bounces) >= 2 and (np.diff(energy) < 1e-6).all()
    assert energy[-1] < 0.2 * energy[0]


def test_with_no_spin_its_speed_across_the_turf_never_rises():
    f = ball.fly([0, 0, 2.0], [14, -5, 4], 3.0)
    across = _along_the_nodes(f, lambda v, p: np.linalg.norm(v[:, :2], axis=1))
    assert (np.diff(across) < 1e-9).all()


def test_a_bounce_lands_on_the_turf_and_takes_height_and_speed_off():
    """A ball with no spin that falls steeply grips: it leaves with its restitution of the speed
    it fell at and 3/5 of its speed across the turf, a hollow sphere's share."""
    f = ball.fly([0, 0, 2.0], [8, 0, 0], 2.0, pitch=(0.6, 1.0, 1.0))
    b = f.bounces[0]
    assert f.p[b, 2] == pytest.approx(R, abs=1e-12)
    assert f.at(f.t[b])[0, 2] == pytest.approx(R, abs=1e-12)
    assert f.v_out[b, 2] == pytest.approx(-0.6 * f.v_in[b, 2])
    assert f.v_out[b, 0] == pytest.approx(0.6 * f.v_in[b, 0])
    assert f.at(np.linspace(0, 2, 2001))[:, 2].min() > R - 1e-9


def test_a_shallow_bounce_slides_and_loses_only_what_friction_takes():
    f = ball.fly([0, 0, 0.3], [20, 0, -1], 0.5, pitch=(0.6, 1.0, 0.3))
    b = f.bounces[0]
    assert f.v_in[b, 0] - f.v_out[b, 0] == pytest.approx(0.3 * 1.6 * -f.v_in[b, 2])


def test_a_drop_from_fifas_height_rebounds_inside_fifas_range():
    """Dropped with its underside at 2 m, at either end of RESTITUTION: the rebound's top lies in
    0.45 to 1.15 m, less the little the air takes."""
    tops = []
    for rest in ball.RESTITUTION:
        f = ball.fly([0, 0, R + ball.DROP_M], [0, 0, 0], 2.0, pitch=(rest, 1.0, 0.6))
        after = np.linspace(f.t[f.bounces[0]], f.t[f.bounces[1]], 400)
        tops.append(f.at(after)[:, 2].max() - R)
    assert 0.40 < tops[0] < 0.45 and 1.02 < tops[1] < 1.15


def test_a_firm_low_pass_slides_then_rolls():
    """Off the boot with no spin it slides, braked by the friction, down to about 3/5 of its
    speed; from there it rolls, braked only by the rolling resistance and the air."""
    mu, roll = 0.6, 1.0
    f = ball.fly([0, 0, R], [15, 0, 0], 4.0, pitch=(0.6, roll, mu))
    assert (f.p[:, 2] == R).all() and len(f.bounces) == 0
    early = (f.velocity(0.0)[0, 0] - f.velocity(0.2)[0, 0]) / 0.2
    assert mu * ball.GRAVITY < early < mu * ball.GRAVITY + 3.0
    speed = np.linalg.norm(f.velocity(np.linspace(0, 4, 401)), axis=1)
    brake = -np.gradient(speed, 0.01)
    rolling = np.flatnonzero(brake[5:] < 0.5 * mu * ball.GRAVITY)[0] + 5
    assert 0.5 * 15 < speed[rolling] < 0.6 * 15
    v = speed[rolling + 20]
    assert brake[rolling + 20] == pytest.approx(
        roll + ball.AERO * ball.drag_coefficient(v) * v * v, abs=0.05)


def test_the_closed_form_is_the_simulation_to_a_millimetre():
    start, v = np.array([[1.0, 2.0, 1.2]]), np.array([[16.0, -4.0, 7.0]])
    n, h = ball._steps(3.0)
    centres, *_ = ball._march(start, v, ball._lift(v[:, :2], np.array([0.25]),
                                                  np.array([0.15])), np.array([ball.PITCH]),
                              n, h)
    f = ball.fly(start[0], v[0], 3.0, side=0.25, lift=0.15)
    assert np.abs(f.at(np.arange(n + 1) * h) - centres[0]).max() < 1e-3


def test_side_spin_bends_the_path_and_lift_holds_the_ball_up():
    plain = ball.fly([0, 0, R], [20, 0, 8], 1.0)
    bent = ball.fly([0, 0, R], [20, 0, 8], 1.0, side=0.3)
    held = ball.fly([0, 0, R], [20, 0, 8], 1.0, lift=0.3)
    assert abs(plain.at(1.0)[0, 1]) < 1e-9 and bent.at(1.0)[0, 1] > 1.0
    assert held.at(1.0)[0, 2] > plain.at(1.0)[0, 2] + 1.0


def _sampled(f: ball.Flight, seconds: float, noise: float, seed: int
             ) -> tuple[np.ndarray, np.ndarray]:
    """The flight at 25 fps with `noise` metres on each sample but the first and the last, the
    contacts."""
    t = np.arange(0, seconds + 1e-9, 0.04)
    track = f.at(t)
    track[1:-1] += np.random.default_rng(seed).normal(0, noise, track[1:-1].shape)
    return t, track


def test_the_fit_recovers_a_flight_it_was_given_meets_both_contacts_and_bounces_on_the_turf():
    truth = ball.fly([0, 0, R], [13, 4, 6.5], 2.4, pitch=(0.65, 1.2, 0.5))
    t, track = _sampled(truth, 2.4, 0.05, 0)
    f = ball.fit(t, track)
    assert np.abs(f.at(t) - truth.at(t)).max() < 0.25
    assert f.at(0.0)[0] == pytest.approx(track[0], abs=1e-12)
    assert f.at(t[-1])[0] == pytest.approx(track[-1], abs=1e-9)
    assert len(f.bounces) and f.p[f.bounces, 2] == pytest.approx(R, abs=1e-12)


def test_a_header_can_send_the_ball_down():
    """A flight that leaves a head downwards is fitted as one: nothing makes a contact launch the
    ball up."""
    truth = ball.fly([0, 0, 2.3], [9, 0, -4], 1.2)
    t, track = _sampled(truth, 1.2, 0.03, 1)
    f = ball.fit(t, track)
    assert f.v_out[0, 2] < -2.5 and np.abs(f.at(t) - truth.at(t)).max() < 0.2


def test_a_ball_the_tracking_holds_up_is_never_fitted_onto_the_turf():
    """Between two contacts 1.12 s apart the tracking brings the ball down a straight line from
    2.0 to 1.5 m, which no free flight follows: the fit takes the arc gravity asks, over the
    tracking, and not the dive and bounce that would lie nearer to it."""
    t = np.arange(0, 1.12 + 1e-9, 0.04)
    track = np.c_[8 * t, np.zeros(len(t)), 2.0 - 0.5 * t / t[-1]]
    f = ball.fit(t, track)
    z = f.at(np.linspace(0, t[-1], 200))[:, 2]
    assert len(f.bounces) == 0 and z.min() > 1.4 and z.max() > 3.0


def test_a_pass_along_the_turf_is_fitted_on_the_turf_and_leaves_at_its_fastest():
    truth = ball.fly([0, 0, R], [16, 0, 0], 1.8)
    t, track = _sampled(truth, 1.8, 0.05, 2)
    track[:, 2] = R
    f = ball.fit(t, track)
    speed = np.linalg.norm(f.velocity(np.linspace(0, 1.8, 91)), axis=1)
    assert (f.p[:, 2] == R).all() and speed.argmax() == 0 and (np.diff(speed) < 1e-9).all()
    assert f.v_out[0, 0] == pytest.approx(16, abs=1.0)


def test_a_stretch_that_ends_with_no_contact_is_fitted_without_one():
    truth = ball.fly([0, 0, 1.0], [12, 2, 5], 1.0)
    t, track = _sampled(truth, 1.0, 0.03, 3)
    f = ball.fit(t, track, arrive=False)
    assert np.abs(f.at(t) - truth.at(t)).max() < 0.15


def test_a_curling_ball_is_fitted_with_its_spin():
    truth = ball.fly([0, 0, R], [22, 0, 9], 1.6, side=0.3)
    t, track = _sampled(truth, 1.6, 0.03, 4)
    f = ball.fit(t, track)
    assert np.abs(f.at(t) - truth.at(t))[:, :2].max() < 0.25


def test_a_shot_is_fitted_round_a_body_in_its_way():
    """A shot along the turf with a post of points standing 2 cm off its line: fitted blind it
    goes through the post, and fitted with the post as a body no sample comes within a radius."""
    truth = ball.fly([0, 0, R], [14, 0, 0], 0.8)
    t, track = _sampled(truth, 0.8, 0.0, 0)
    k = 12
    post = np.c_[np.full(30, track[k, 0]), np.full(30, 0.02), np.linspace(0, 1.2, 30)]
    bodies = [post if abs(j - k) <= 1 else np.zeros((0, 3)) for j in range(len(t))]

    def gap(f: ball.Flight) -> float:
        return min(np.linalg.norm(post - f.at(t[j])[0], axis=1).min() for j in (k - 1, k, k + 1))

    assert gap(ball.fit(t, track, arrive=False)) < R
    assert gap(ball.fit(t, track, arrive=False, bodies=bodies)) >= R


def _filtered(track: np.ndarray, half: int = 2) -> np.ndarray:
    """`track` (T, 3) under a centred mean of 2 * half + 1 samples, which spreads a touch over the
    frames next to it as a provider's filter does; the ends held."""
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    padded = np.pad(track, ((half, half), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, d], kernel, "valid") for d in range(3)], 1)


def _struck(before: list[float], after: list[float], at: float, start: list[float]
            ) -> np.ndarray:
    """(41, 3) a ball at 10 fps from `start`, at velocity `before` until `at` seconds and
    `after` from then on, straight either side."""
    t = np.arange(41)[:, None] / 10
    corner = np.array(start) + np.array(before) * at
    return np.where(t < at, np.array(start) + np.array(before) * t,
                    corner + np.array(after) * (t - at))


def test_a_kick_is_read_through_the_filter_that_spreads_it():
    """A ball rolling along x at 8 m/s is struck at 2.03 s, between two frames, and leaves along
    y at 15 m/s; the track is filtered over five frames. Its velocity gains those 15 m/s on the
    frame of the kick and nothing a second either side of it, and the contact is read where the
    two straight parts meet, 16.24 m along, with the velocities either side: within a quarter
    of a frame and 0.3 m, the side that still holds a filtered sample within 0.7 m/s."""
    track = _filtered(_struck([8, 0, 0], [0, 15, 0], 2.03, [0, 0, R]))
    across, up = ball.changes(track, 10.0)
    (peak,) = ball.peaks(across, ball.CHANGE_MPS)
    assert peak == 21 and across[peak] == pytest.approx(15.0, abs=0.1)
    assert across[8:11].max() < 1e-9 and across[31:34].max() < 1e-9 and not up.any()
    t, point, came, left = ball.contact(track, int(peak), 10.0)
    assert t == pytest.approx(20.3, abs=0.25)
    assert point == pytest.approx([16.24, 0.0, R], abs=0.3)
    assert came == pytest.approx([8, 0, 0], abs=0.7) and left == pytest.approx([0, 15, 0], abs=0.1)


def test_a_header_is_read_under_the_height_the_filter_leaves_it_at():
    """A ball coming down at 7 m/s and 6 m/s across the turf is headed back up at 2 m, 1.52 s in:
    the filter rounds its lowest point up, and the contact is read at the corner under it, with
    the fall turned upwards by the 14 m/s of the two straight parts."""
    track = _filtered(_struck([6, 0, -7], [-5, 0, 7], 1.52, [0, 0, 2 + 7 * 1.52]))
    across, up = ball.changes(track, 10.0)
    peak = int(np.maximum(across, up).argmax())
    assert up[peak] == pytest.approx(14.0, abs=0.2)
    _, point, came, left = ball.contact(track, peak, 10.0)
    assert track[:, 2].min() > 2.8 and point[2] == pytest.approx(2.0, abs=0.05)
    assert came[2] == pytest.approx(-7, abs=0.01) and left[2] == pytest.approx(7, abs=0.2)
    assert ball.aloft(track, peak, 10.0)


def test_a_free_ball_shows_no_touch_and_a_bounce_is_told_by_the_turf():
    """A firm low pass slides and rolls with nothing a touch would leave. A lofted ball's bounce
    turns its fall upwards as a header does, and two straight lines cross over it, so the height
    they give does not tell it from one; the track's own lowest sample beside it does."""
    low = ball.fly([0, 0, R], [15, 0, 0], 3.0).at(np.arange(31) / 10)
    across, up = ball.changes(low, 10.0)
    assert across.max() < 1e-9 and not up.any()
    lofted = ball.fly([0, 0, 1.5], [12, 0, 6], 3.0).at(np.arange(31) / 10)
    across, up = ball.changes(lofted, 10.0)
    turned = ball.peaks(up, ball.CHANGE_MPS)
    assert across.max() < 1e-9 and len(turned) == 2
    assert max(ball.contact(lofted, int(k), 10.0)[1][2] for k in turned) > ball.AIRBORNE_M
    assert not any(ball.aloft(lofted, int(k), 10.0) for k in turned)


def test_the_push_of_a_touch_leaves_out_the_slowing_a_free_ball_does():
    """A ball turned from x to y was pushed along y, the speed it lost along x being its own to
    lose; one stopped dead, or sent back faster than it came, was pushed back; a header that
    sends it back up was pushed up and back; and a change under a touch's size is no push. A
    free ball loses at most what the turf's friction takes in the 0.7 s between the two
    velocities, 6.87 m/s, so of the 10 m/s a ball stopped dead loses the rest is the touch's."""
    assert ball.push(np.array([5.0, 0, 0]), np.array([0, 15.0, 0]), flat=True) == pytest.approx(
        [0, 1, 0])
    assert ball.impulse(np.array([10.0, 0, 0]), np.zeros(3)) == pytest.approx(
        [-10 + 1.0 * 9.81 * 0.7, 0, 0])
    assert ball.push(np.array([10.0, 0, 0]), np.zeros(3)) == pytest.approx([-1, 0, 0])
    assert ball.push(np.array([6.0, 0, 0]), np.array([-20.0, 0, 0])) == pytest.approx([-1, 0, 0])
    up_and_back = ball.push(np.array([6.0, 0, -7]), np.array([-5.0, 0, 7]))
    assert up_and_back == pytest.approx(np.array([-5, 0, 14]) / np.hypot(5, 14))
    assert ball.push(np.array([8.0, 0, 0]), np.array([8.0, 0.5, 0])) is None
    assert ball.push(np.full(3, np.nan), np.zeros(3)) is None


def test_level_is_the_body_at_the_balls_height_and_its_crown_under_a_higher_ball():
    """A body of points up a vertical line to 1.8 m: a ball at 1 m meets it there, and one the
    tracking has at 3 m meets its top."""
    body = np.c_[np.zeros(181), np.zeros(181), np.linspace(0, 1.8, 181)]
    assert ball.level(body, 1.0)[2] == pytest.approx(1.0, abs=0.01)
    assert ball.level(body, 3.0)[2] == pytest.approx(1.8 - ball.SLAB_M / 2, abs=0.01)


def test_a_ball_that_stays_up_longer_than_it_could_fall_is_held():
    """Held at 1.2 m for 3 s it is in a player's hands; thrown from 0.5 m up to 1.7 m and back in
    1 s it is a flight; and one that comes down to the turf between the two touches is never
    held."""
    t = np.arange(25) / 25
    assert ball.held(np.full(75, 1.2), 25.0)
    assert not ball.held(1.7 - ball.GRAVITY / 2 * (t - 0.5) ** 2, 25.0)
    assert not ball.held(np.r_[np.full(40, 1.2), 0.1, np.full(34, 1.2)], 25.0)


def test_leaving_is_the_way_and_the_speed_the_kicked_ball_reaches():
    """A ball rolling along x at 2 m/s is kicked at frame 20 along y and takes five frames of the
    tracking to reach 15 m/s: it leaves along y at 15, not at the 3 of the frame after the kick."""
    speed = np.r_[np.zeros(20), np.linspace(3, 15, 5), np.full(15, 15.0)]
    step = np.c_[np.where(np.arange(40) < 20, 2.0, 0.0), speed] / 10
    track = np.c_[np.cumsum(step, axis=0), np.full(40, R)]
    way, out = ball.leaving(track, 20, 10.0)
    assert out == pytest.approx(15.0) and way == pytest.approx([0.0, 1.0])


def test_strike_finds_the_kicking_foot_and_frame_under_a_faster_stride():
    """The left foot swings at 12 m/s along x, a stride; the right kicks along y at up to 9 m/s,
    fastest on frame 12: the kick is the right foot's, on 12. Its path is the speed summed by
    trapezoids, which centres each step's speed on its frame; summed as a plain cumulative sum,
    frames 11 and 12 tie to the last bit and the build of numpy picks either."""
    frames = np.arange(25)
    feet = np.zeros((25, 2, 3))
    feet[:, 0, 0] = 12 / 25 * frames
    kick = 9 * np.exp(-0.5 * ((frames - 12) / 2) ** 2)
    feet[:, 1, 1] = (np.cumsum(kick) - kick / 2) / 25
    frame, foot, speed = ball.strike(feet, np.array([0.0, 1.0]), 10, 5, 25.0)
    assert (frame, foot) == (12, 1) and speed > 8


def test_against_sits_the_ball_on_the_asked_side_touching_and_never_inside():
    """Two boots 12 cm apart along y, the ball asked on the first one's side towards the second:
    it sits past both, touching, at the height of its base, and a body 2 m further along the
    line does not carry it there; asked over the first, on top of it."""
    rng = np.random.default_rng(5)
    boot = rng.normal(0, 1, (300, 3))
    boot = 0.05 * boot / np.linalg.norm(boot, axis=1, keepdims=True) * [3, 1, 1] + [0, 0, 0.05]
    both = np.r_[boot, boot + [0, 0.12, 0]]
    centre = ball.against(both, np.array([0.0, 0.0, R]), np.array([0.0, 1.0, 0.0]))
    touching = R + ball.CLEAR_M
    assert np.linalg.norm(both - centre, axis=1).min() == pytest.approx(touching, abs=1e-9)
    assert centre[1] > 0.12 and centre[2] == R
    further = ball.against(np.r_[both, boot + [0, 2.0, 0]], np.array([0.0, 0.0, R]),
                           np.array([0.0, 1.0, 0.0]))
    assert further == pytest.approx(centre)
    over = ball.against(boot, boot.mean(0), np.array([0.0, 0.0, 1.0]))
    assert np.linalg.norm(boot - over, axis=1).min() == pytest.approx(touching, abs=1e-9)
    assert over[2] > 0.1


def test_carry_touches_are_the_ends_of_the_boots_swings_with_the_ball_speeding_up():
    """A carrier running along x whose boot reaches furthest ahead on frames 10 and 30; the ball
    speeds up only around 10."""
    frames = np.arange(40)
    tracked = np.c_[0.2 * frames, np.zeros(40)]
    reach = 0.4 * np.cos((frames - 10) * 2 * np.pi / 20)
    boots = np.c_[tracked[:, 0] + reach, np.zeros(40), np.zeros(40)][:, None, :]
    rises = np.abs(frames - 10) <= 1
    assert ball.carry_touches(boots, tracked, rises, 0, 39, []) == [10]
    assert ball.carry_touches(boots, tracked, rises, 0, 39, [11]) == []


def test_a_level_stretch_the_signal_goes_on_rising_from_is_no_peak():
    """A top is the first frame of a level stretch the signal falls from: a level stretch it then
    rises from is on its way up, and only the top it reaches counts."""
    assert ball.peaks(np.array([1.0, 5, 5, 6, 2]), 4.0).tolist() == [3]
    assert ball.peaks(np.array([1.0, 5, 5, 2, 6, 6]), 4.0).tolist() == [1, 4]


def test_against_stops_short_of_another_body_and_sits_the_ball_beside_it():
    """A boot with another player's shin 20 cm along y, the ball asked on that side: it does not
    end past him, as it ends past the toucher's own other boot, but touching the boot on the
    nearest side that is clear of both; a body 2 m along changes nothing."""
    rng = np.random.default_rng(5)
    boot = rng.normal(0, 1, (300, 3))
    boot = 0.05 * boot / np.linalg.norm(boot, axis=1, keepdims=True) * [3, 1, 1] + [0, 0, 0.05]
    shin = np.c_[np.zeros(40), np.full(40, 0.20), np.linspace(0, 0.5, 40)]
    base, toward, touching = np.array([0.0, 0.0, R]), np.array([0.0, 1.0, 0.0]), R + ball.CLEAR_M
    centre = ball.against(boot, base, toward, others=shin)
    assert centre[1] < 0.20 and centre[2] == R
    assert np.linalg.norm(boot - centre, axis=1).min() == pytest.approx(touching, abs=1e-9)
    assert np.linalg.norm(shin - centre, axis=1).min() >= touching - 1e-9
    alone = ball.against(boot, base, toward)
    assert ball.against(boot, base, toward, others=shin + [0, 2.0, 0]) == pytest.approx(alone)


def test_a_ball_inside_a_limb_is_moved_out_of_it_the_short_way():
    """A shin, points 5 cm round a vertical axis: a ball's centre 1 cm from the axis, inside it,
    and one 12 cm from it, grazing it, are both moved across the turf to a radius and CLEAR_M
    from the shin on the side they lay on, and one clear of it is left where it is."""
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    shin = np.concatenate([np.c_[0.05 * np.cos(turn), 0.05 * np.sin(turn), np.full(24, z)]
                           for z in np.linspace(0.0, 0.5, 26)])
    for off in (0.01, 0.12):
        centre = np.array([off, 0.0, R])
        moved = centre + np.r_[ball.aside(shin, centre), 0.0]
        assert np.linalg.norm(shin - moved, axis=1).min() >= R + ball.CLEAR_M - 1e-3
        assert moved[0] > 0.15 and abs(moved[1]) < 0.05
    assert ball.aside(shin, np.array([0.4, 0.0, R])) == pytest.approx([0.0, 0.0])


def test_a_ball_whose_rim_keeps_up_with_it_rolls_from_the_start():
    """Launched along the turf at 3.2 m/s, a ball with no spin slides down to three fifths of its
    speed, and one whose rim already runs at 3.2 m/s rolls: after 0.3 s the first is under 2.1
    m/s and the second over 2.7, having lost the rolling resistance and the air's alone. A
    flight ends with the rim's speed it then has, the ball's own once it rolls."""
    struck = ball.fly([0, 0, R], [3.2, 0, 0], 1.0)
    rolling = ball.fly([0, 0, R], [3.2, 0, 0], 1.0, spin=(3.2, 0.0))
    assert struck.velocity(0.3)[0, 0] < 2.1 < 2.7 < rolling.velocity(0.3)[0, 0]
    assert rolling.spin == pytest.approx(rolling.v_in[-1, :2])
    assert struck.spin == pytest.approx(struck.v_in[-1, :2])


def test_a_contact_leaves_the_part_of_the_roll_that_goes_the_way_the_ball_leaves():
    """A ball that came rolling at 8 m/s and is struck back at 12 leaves as any struck ball does,
    sliding, and struck across its way it does not bend back to where it rolled. Pushed on the
    same way at 12 it keeps the 8 its rim had, so it has less slip to lose than a struck one."""
    for way in ([-12.0, 0, 0], [0, 12.0, 0]):
        kept = ball.fly([0, 0, R], way, 2.0, spin=(8.0, 0.0))
        assert kept.at(2.0) == pytest.approx(ball.fly([0, 0, R], way, 2.0).at(2.0), abs=1e-9)
    on = ball.fly([0, 0, R], [12.0, 0, 0], 0.3, spin=(8.0, 0.0)).velocity(0.3)[0, 0]
    assert on > ball.fly([0, 0, R], [12.0, 0, 0], 0.3).velocity(0.3)[0, 0] + 0.2


def test_against_a_boot_ends_on_the_boot_and_not_on_the_calf_over_it():
    """A boot along x with its own calf leaning back over the heel, the ball asked behind it:
    straight back it ends against the calf, over 13 cm from the boot. Told the part it sits on,
    it turns to the first way whose seat is within half of CLEAR_M of touching the boot, clear
    of the calf too; with no calf in the way it sits behind the heel as asked."""
    rng = np.random.default_rng(5)
    boot = rng.normal(0, 1, (300, 3))
    boot = 0.05 * boot / np.linalg.norm(boot, axis=1, keepdims=True) * [3, 1, 1] + [0, 0, 0.05]
    calf = np.c_[np.linspace(-0.22, -0.30, 30), np.zeros(30), np.linspace(0.13, 0.45, 30)]
    leg, base, back = np.r_[boot, calf], np.array([0.0, 0.0, R]), np.array([-1.0, 0.0, 0.0])
    touching = R + ball.CLEAR_M
    assert np.linalg.norm(boot - ball.against(leg, base, back), axis=1).min() > 0.13
    centre = ball.against(leg, base, back, on=boot)
    assert np.linalg.norm(boot - centre, axis=1).min() <= touching + ball.CLEAR_M / 2
    assert np.linalg.norm(leg - centre, axis=1).min() >= touching - 1e-9
    assert (centre - base) @ back > 0
    assert ball.against(boot, base, back, on=boot) == pytest.approx(ball.against(boot, base, back))


def test_a_flight_fitted_from_a_rolling_ball_leaves_at_the_speed_it_rolls_at():
    """A ball that rolls past at 3.2 m/s, fitted as a flight that starts with its rim at that
    speed, leaves at 3.2 m/s; fitted as a struck ball, which slides before it rolls, it has to
    leave faster to cover the same ground, the speed a touch with no push would seem to add."""
    truth = ball.fly([0, 0, R], [3.2, 0, 0], 1.6, spin=(3.2, 0.0))
    t, track = _sampled(truth, 1.6, 0.0, 0)
    assert ball.fit(t, track, spin=(3.2, 0.0)).v_out[0, 0] == pytest.approx(3.2, abs=0.15)
    assert ball.fit(t, track).v_out[0, 0] > 3.7


def _recomputed(run, hi):
    """What `ball._differenced` replaces: the residuals at a point flown alone, and the jacobian
    flown again with the point and its moved copies."""
    def fun(z):
        return run(z[None])[0]

    def jacobian(z):
        step = np.where(z + 1e-4 > hi, -1e-4, 1e-4)
        r = run(np.r_[z[None], z + np.diag(step)])
        return ((r[1:] - r[0]) / step[:, None]).T

    return fun, jacobian


def test_a_fit_that_flies_its_jacobian_with_its_point_is_the_same_to_the_bit(monkeypatch):
    """A lofted ball that curls, a pass along the turf, a shot past a post that a flight would
    enter, a stretch with no contact at its end and a ball that comes rolling: each flight fitted
    with the jacobian flown beside the point the solver accepts is, to the bit, the one fitted
    with it flown again, on fewer runs of the simulation."""
    post_at, cases = 12, []
    for f, seconds, noise, kw in ((ball.fly([0, 0, R], [22, 0, 9], 1.6, side=0.3), 1.6, 0.03, {}),
                                  (ball.fly([0, 0, R], [16, 0, 0], 1.8), 1.8, 0.05, {}),
                                  (ball.fly([0, 0, R], [14, 0, 0], 0.8), 0.8, 0.0, {"body": 1}),
                                  (ball.fly([0, 0, 1.0], [12, 2, 5], 1.0), 1.0, 0.03,
                                   {"arrive": False}),
                                  (ball.fly([0, 0, R], [3.2, 0, 0], 1.6, spin=(3.2, 0.0)), 1.6,
                                   0.0, {"spin": (3.2, 0.0)})):
        t, track = _sampled(f, seconds, noise, len(cases))
        if kw.pop("body", None):
            post = np.c_[np.full(30, track[post_at, 0]), np.full(30, 0.02), np.linspace(0, 1.2, 30)]
            kw["bodies"] = [post if abs(j - post_at) <= 1 else np.zeros((0, 3))
                            for j in range(len(t))]
        cases.append((t, track, kw))
    runs = []
    march = ball._march

    def counted(*args, **kwargs):
        runs[-1] += 1
        return march(*args, **kwargs)

    monkeypatch.setattr(ball, "_march", counted)
    fitted = {}
    for name, how in (("shared", ball._differenced), ("again", _recomputed)):
        monkeypatch.setattr(ball, "_differenced", how)
        runs.append(0)
        fitted[name] = [ball.fit(t, track, **kw) for t, track, kw in cases]
    for one, other in zip(fitted["shared"], fitted["again"]):
        for k in ("t", "p", "v_in", "v_out", "spin"):
            assert getattr(one, k).tobytes() == getattr(other, k).tobytes(), k
    assert runs[0] < 0.7 * runs[1]


def test_a_fit_that_reads_a_body_through_its_tree_is_the_same_to_the_bit(monkeypatch):
    """A shot past a post that a flight would enter, and a pass through a cloud of 3,000 body
    points a sample, some within a radius of the tracking: fitted with each sample's body read
    through its k-d tree, only the points within reach of a centre, each flight is to the bit the
    one fitted with every point read, as before (`_every_point`)."""
    truth = ball.fly([0, 0, R], [14, 0, 0], 0.8)
    t, track = _sampled(truth, 0.8, 0.0, 0)
    post = np.c_[np.full(30, track[12, 0]), np.full(30, 0.02), np.linspace(0, 1.2, 30)]
    cases = [(t, track, [post if abs(j - 12) <= 1 else np.zeros((0, 3)) for j in range(len(t))])]
    truth = ball.fly([0, 0, R], [13, 3, 4], 1.2)
    t, track = _sampled(truth, 1.2, 0.04, 1)
    rng = np.random.default_rng(2)
    cases.append((t, track, [p + rng.normal(0, 0.6, (3000, 3)) * [1, 1, 0.5] for p in track]))

    def _every_point(centres, body, tree):
        return np.linalg.norm(centres[:, None] - body[None], axis=-1).min(1)

    fitted = {}
    for name, how in (("tree", ball._gaps), ("every", _every_point)):
        monkeypatch.setattr(ball, "_gaps", how)
        fitted[name] = [ball.fit(t, track, arrive=False, bodies=b) for t, track, b in cases]
    for one, other in zip(fitted["tree"], fitted["every"]):
        for k in ("t", "p", "v_in", "v_out", "spin"):
            assert getattr(one, k).tobytes() == getattr(other, k).tobytes(), k


def test_the_simulation_s_own_norm_and_cross_product_are_numpy_s_to_the_bit(monkeypatch):
    """`_norm` and `_cross` against numpy's own on the shapes the simulation reads, a column of
    vectors, a view of their first two values and broadcast rows; and a lofted ball that curls,
    a pass along the turf and a pass through a cloud of body points, fitted with them and with
    numpy's own: the same flights to the bit."""
    rng = np.random.default_rng(3)
    v, lift = rng.normal(0, 20, (9, 3)), rng.normal(0, 0.4, (9, 3))
    for x in (v, v[:, :2], rng.normal(0, 1, (5000, 3)) - v[0]):
        assert ball._norm(x).tobytes() == np.linalg.norm(x, axis=-1).tobytes()
        assert (ball._norm(x, keepdims=True).tobytes()
                == np.linalg.norm(x, axis=-1, keepdims=True).tobytes())
    for a, b in ((lift, v), (lift[:1], v), (v, lift)):
        assert ball._cross(a, b).tobytes() == np.cross(a, b).tobytes()
    cases = []
    for f, seconds, noise, cloud in ((ball.fly([0, 0, R], [22, 0, 9], 1.6, side=0.3), 1.6, 0.03,
                                      False),
                                     (ball.fly([0, 0, R], [16, 0, 0], 1.8), 1.8, 0.05, False),
                                     (ball.fly([0, 0, R], [13, 3, 4], 1.2), 1.2, 0.04, True)):
        t, track = _sampled(f, seconds, noise, len(cases))
        bodies = [p + rng.normal(0, 0.6, (3000, 3)) * [1, 1, 0.5] for p in track] if cloud else None
        cases.append((t, track, bodies))
    fitted = {}
    for name, norm, cross in (("own", ball._norm, ball._cross),
                              ("numpy", lambda x, keepdims=False: np.linalg.norm(
                                  x, axis=-1, keepdims=keepdims), np.cross)):
        monkeypatch.setattr(ball, "_norm", norm)
        monkeypatch.setattr(ball, "_cross", cross)
        fitted[name] = [ball.fit(t, track, bodies=b) for t, track, b in cases]
    for one, other in zip(fitted["own"], fitted["numpy"]):
        for k in ("t", "p", "v_in", "v_out", "spin"):
            assert getattr(one, k).tobytes() == getattr(other, k).tobytes(), k


def _air_as_it_was(v, lift):
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    a = ball.AERO * speed * (np.cross(lift, v) - ball.drag_coefficient(speed) * v)
    a[:, 2] -= ball.GRAVITY
    return a


def _rub_as_it_was(across, spin, most):
    slip = across - spin
    size = np.linalg.norm(slip, axis=-1)
    took = slip * (np.minimum(most, ball.SLIP_SHARE * size) / np.maximum(size, 1e-12))[:, None]
    ahead = (slip * across).sum(-1) <= 0
    took[ahead] = 0.0
    return took, np.where(ahead[:, None], across, spin + ball.SPIN_GAIN * took)


def _march_as_it_was(p, v, lift, pitch, n, h, spin=None):
    """`ball._march` as it was written before its own norm, cross product and columns, line for
    line on numpy's: what the faster one replaces."""
    p, v = np.array(p, float), np.array(v, float)
    rest, roll, mu = pitch.T
    speed = np.linalg.norm(v[:, :2], axis=1, keepdims=True)
    way = v[:, :2] / np.maximum(speed, 1e-12)
    rim = (np.zeros((len(p), 2)) if spin is None else
           way * np.clip((way * np.asarray(spin, float)).sum(1, keepdims=True), 0, speed))
    air = (p[:, 2] > R + 1e-9) | (v[:, 2] > ball.ROLL_VZ)
    p[~air, 2], v[~air, 2] = R, 0.0
    centres, velocities = np.empty((len(p), n + 1, 3)), np.empty((len(p), n + 1, 3))
    centres[:, 0], velocities[:, 0], hits = p, v, []
    for i in range(n):
        k1 = _air_as_it_was(v, lift)
        k2 = _air_as_it_was(v + h / 2 * k1, lift)
        k3 = _air_as_it_was(v + h / 2 * k2, lift)
        k4 = _air_as_it_was(v + h * k3, lift)
        p_air, v_air = p + h * v + h * h / 6 * (k1 + k2 + k3), v + h / 6 * (k1 + 2 * (k2 + k3) + k4)
        across = v[:, :2]
        took, turned = _rub_as_it_was(across, rim, mu * ball.GRAVITY * h)
        rolling = np.linalg.norm(across - took - turned, axis=-1) < 1e-9
        speed = np.linalg.norm(across, axis=-1, keepdims=True)
        slowed = across - took - ball.AERO * ball.drag_coefficient(speed) * speed * across * h
        size = np.linalg.norm(slowed, axis=-1, keepdims=True)
        slowed = np.where(rolling[:, None], slowed * np.maximum(1 - roll[:, None] * h
                                                                / np.maximum(size, 1e-12), 0),
                          slowed)
        turned = np.where(rolling[:, None], slowed, turned)
        p_turf = np.c_[p[:, :2] + h / 2 * (across + slowed), np.full(len(p), R)]
        v_turf = np.c_[slowed, np.zeros(len(p))]
        land = air & (p_air[:, 2] < R)
        if land.any():
            f = ((p[land, 2] - R) / (p[land, 2] - p_air[land, 2]))[:, None]
            at, came = p[land] + f * (p_air[land] - p[land]), v[land] + f * (v_air[land] - v[land])
            up = -rest[land] * came[:, 2]
            took, rim[land] = _rub_as_it_was(came[:, :2], rim[land],
                                             mu[land] * (1 + rest[land]) * -came[:, 2])
            left = np.c_[came[:, :2] - took, np.where(up < ball.ROLL_VZ, 0.0, up)]
            dt = (1 - f) * h
            p_air[land] = (at + left * dt
                           - np.c_[0, 0, ball.GRAVITY / 2] * dt * dt * (left[:, 2:] > 0))
            v_air[land] = left - np.c_[0, 0, ball.GRAVITY] * dt * (left[:, 2:] > 0)
            p_air[land, 2] = np.maximum(p_air[land, 2], R)
            if land[0]:
                hits.append((float((i + f[0, 0]) * h), at[0].copy(), came[0].copy(),
                             left[0].copy()))
            air[land] = up >= ball.ROLL_VZ
        flying = air | land
        p, v = np.where(flying[:, None], p_air, p_turf), np.where(flying[:, None], v_air, v_turf)
        rim = np.where(flying[:, None], rim, turned)
        centres[:, i + 1], velocities[:, i + 1] = p, v
    return centres, velocities, hits, rim


def test_the_simulation_is_the_one_it_replaces_to_the_bit():
    """Balls lofted, struck down onto the turf, sliding, rolling with the spin they came with and
    spun across the air, nine at a time and alone: every centre, velocity, bounce and rim's speed
    of `ball._march` is to the bit what it was before its own norm, cross product and columns."""
    rng = np.random.default_rng(6)
    for i in range(40):
        c = 9 if i % 2 else 1
        p = np.c_[rng.uniform(-5, 5, (c, 2)), rng.choice([R, rng.uniform(0.3, 2.5)], c)]
        v = np.c_[rng.uniform(-25, 25, (c, 2)), rng.uniform(-8, 12, c)]
        lift = ball._lift(v[:, :2], rng.uniform(-0.4, 0.4, c), rng.uniform(-0.4, 0.4, c))
        pitch = np.c_[rng.uniform(*ball.RESTITUTION, c), rng.uniform(*ball.ROLL_MPS2, c),
                      rng.uniform(*ball.FRICTION, c)]
        spin = None if i % 3 == 0 else rng.uniform(-10, 10, 2)
        n, h = ball._steps(float(rng.uniform(0.3, 3.0)))
        now, then = ball._march(p, v, lift, pitch, n, h, spin), _march_as_it_was(p, v, lift,
                                                                                 pitch, n, h, spin)
        for a, b in ((now[0], then[0]), (now[1], then[1]), (now[3], then[3])):
            assert a.tobytes() == b.tobytes(), i
        assert len(now[2]) == len(then[2]) and all(
            np.array_equal(np.r_[x[0], x[1], x[2], x[3]], np.r_[y[0], y[1], y[2], y[3]])
            for x, y in zip(now[2], then[2])), i
