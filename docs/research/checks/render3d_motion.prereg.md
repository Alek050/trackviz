# Preregistration: the 3D render's motion, read on a second window

Fixed before the second window is built. Its sha256 goes to the decision register.

**Question.** The ball, the touches, the flight of a run and the steadiness of the bodies were
built and their thresholds set on one clip, Klimala's goal in 1996435 (tracking frames 28130 to
28206). Do the same checks, with nothing retouched, hold on another passage of play?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under the
render's motion, written before anything was built.

**The window.** Match 1925299, tracking frames 44214 to 44290: the other match with body pose, its
one goal by the events' running score (frame 44283, a possession that ends in a pass), and the same
frames either side of the last kick as the clip, 69 before and 7 after. Chosen by that rule on the
events, without reading its tracking or its pose; 77 consecutive tracked frames of one period.

**What is run.** `python docs/prototypes/viewer3d/check_realism.py --window 1925299 44214 44290
--save docs/prototypes/viewer3d/confirm_arrays.npz`, once, on the code as it stands when this sheet
is hashed. Nothing in `src/trackviz/ball.py`, `src/trackviz/avatar.py`,
`docs/prototypes/viewer3d/build_data.py` or `check_realism.py` is fitted to the window: every
constant in them was set on the clip or comes from a source they cite.

**The checks and their thresholds**, as `check_realism.py` holds them and prints PASS or FAIL for:

1. The ball meets the body at each touch: its centre within 2 cm of a radius (11 cm) from the
   nearest point of the boot, or of the player's whole body at a touch in the air, where a ball
   under his head comes off his shoulder or his chest.
2. The ball never passes through a body: on no pose frame is its centre nearer a body as drawn
   than a radius less 0.5 cm. The player at whose feet the ball is, within 2 pose frames of his
   touch, is left out: his own body and the tracking's ball disagree there by up to a metre, and
   how often the ball overlaps it is reported beside the check.
3. A ball nothing touches never speeds up: within a flight its speed across the turf rises by at
   most 0.05 m/s.
4. A bounce takes speed off the ball: after each bounce its speed across the turf is no higher,
   and its speed lower, than before it.
5. A bounce lands on the turf: in the flight's closed form the ball's centre is a radius over the
   turf at each bounce, to a micrometre.
6. The touch falls on the strike, per kick (a pass, a shot or a clearance of the events): the
   touch is within 3 pose frames (0.12 s) of the provider's event, and the fastest point of the
   striking boot moves the way the ball leaves at no less than the ball's speed plus 0.65 of the
   speed it came at along that way, over 1.65, the largest ball-to-foot speed ratio Kellis & Katis
   (2007) report. The ball's way and speeds are the tracking's own, not the fitted flight's: where
   it is fastest within 0.6 s after the event, and its mean velocity over the 0.6 s before.
7. A runner leaves the turf: of the measured body-frames at 4 m/s or more, 10% or more have their
   lowest boot point over the turf, and no boot stands more than 10 cm over it.
8. A boot on the turf stays put: of the steps of a measured body on the turf (its lowest boot
   point under 1 mm on both frames) with a boot point under 2 cm on both, at most 15% have no
   point that moves under 10 cm.
9. No body thrashes: no measured body's shoulder line or hip line, as drawn, turns in space
   faster than 900 degrees a second between two pose frames.

**The clip, when this sheet was hashed.** Ten of its eleven lines pass, each kick being a line of
its own: checks 1 to 5 and 7 to 9, and two of its three kicks. The line that fails is Hollman's
pass, whose boot moves the ball's way at 9.0 m/s where the ball asks 10.4.

**How it is read.** Each check passes or fails on its own, check 6 kick by kick. The window holds
what the clip holds when every check that passes on the clip passes on it; a kick whose boot is
too slow is a failure of check 6 the clip already has, and is reported with its measure. A check
with nothing to read in the window (no kick, no bounce, no body at 4 m/s) is reported as not read
and counts for neither.

**Reported, deciding nothing.** How far the ball is drawn off the tracking; the ball's underside at
a bounce on the page's 25 samples a second, which the page still joins with lines; the pose's own
foot heights; the body-frames with no pose; the build's time, memory and GPU memory.

**No leak.** The window's arrays are written once, to `confirm_arrays.npz`, which
`~/.claude/holdout.txt` keeps behind Jaime's OK. No constant is changed after they exist.

**Stopping.** One build and one reading. A fault found afterwards is written in a dated file beside
this sheet before any rerun, and both readings are given.

**Failure.** A check that passes on the clip and fails on the window. It is reported as it comes,
with its measure, and nothing is retouched to make it pass.

**Exploratory, and said so.** The thresholds of checks 6 to 9 that are not from a source (3 pose
frames, 10%, 10 cm, 15%, 900 degrees a second) were set on the clip, after its measures were seen,
at what the clip's bodies do with some margin. One clip and one window say nothing of the rest of
either match.
