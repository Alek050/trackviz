# Preregistration: the ball off the body, read on a second window

Fixed before the second window is built with this line. Its sha256 goes to the decision register,
beside those of the code it names.

**Question.** A header that leaves the head it meets, a shot that leaves the boot struck and a
ball that is never inside a body were built on one clip, Klimala's goal in 1996435 (tracking
frames 28130 to 28206), and on the first two windows of that match. Does the drawn ball come off
the body at every contact of another passage of play, with nothing retouched?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under brief 14,
written before the line was read on the window.

**The window.** Match 1925299, tracking frames 44214 to 44290, the window of
`render3d_motion.prereg.md`, chosen there by a rule on the events alone.

**What is run.** `python docs/prototypes/viewer3d/check_realism.py --window 1925299 44214 44290
--save docs/prototypes/viewer3d/confirm_arrays_contacts.npz`, once, on the code as it stands when
this sheet is hashed: `src/trackviz/ball.py`, `src/trackviz/avatar.py`,
`src/trackviz/viewer/data.py` and `docs/prototypes/viewer3d/check_realism.py`, each with its
sha256 in the register.

**The line and its thresholds**, as `check_realism.py` holds them (`off_the_body`). A contact is a
pose frame where the drawn ball sits against a body. Every contact with a flight either side is
read, and the line passes when all three hold at each one:

1. The ball's velocity changes by 1.0 m/s or more between the flight that brings it and the
   flight that takes it.
2. That change makes an angle under 90 degrees with the way out of the body, from the nearest
   point of the part the ball sits on (the boots, or the whole body as drawn) to the ball's
   centre. A body pushes a ball and never pulls it.
3. At a contact off the head or the body, the ball's centre comes no nearer that player's own
   body than a radius less 0.5 cm on the 2 pose frames either side of it, the frames the motion
   sheet's check 2 leaves out for him.

A contact at the edge of what is drawn, with the ball out of play beside it or with the ball in a
player's hands on one side has no flight there and is not read; how many are read is printed.

**Where the thresholds come from.** They were written in the decision register before the clip
was read with the line. The 1.0 m/s is what gravity changes in a tenth of a second, one frame of
the tracking. On 1996435 the tracked ball's velocity changes a median 0.84 m/s with no listed
touch within 3 frames, and 0% of the events' kicks change it by less than 1 m/s
(`render3d_contacts.txt`); the clip's softest touch, read before the line existed, changed it by
1.4 m/s. The 90 degrees and the radius less 0.5 cm have no free number in them, the second being
the motion sheet's own bound.

**What the model does with the same numbers.** `trackviz.viewer.data.ball_as_drawn` fits the
flights and then reads each contact as the line does: one whose velocity changes into the body is
set once more on the side its flights leave by, and a reception, a touch inside a carry or a
contact no event lists that still changes it by under 1.0 m/s, or into the body, is taken out. So
for those three kinds the line is a guard on the model's own consistency and cannot fail short of
a fault in the code. It is a test for the contacts the model always keeps, a pass, a shot, a
clearance, a header or a goalkeeper's ball of the events, and for the third condition, which the
fit only weighs.

**The clip, when this sheet was hashed.** The line passes. Its 7 contacts all have a flight
either side, 6 on a boot and 1 on the body at the ball's height: the ball's velocity changes by
1.1 m/s at the least and 8.6 at the median, at 73 degrees from the way out of the body at the
most, and at the one contact in the air its centre comes no nearer that player's body than 12.0
cm. Thirteen of the clip's fourteen lines pass, each kick a line of its own, and the one that
fails is Hollman's pass, as before the line.

**How it is read.** The line passes or fails as a whole, and a contact that fails is printed with
its pose frame, its player, its part, its change in m/s, its angle and its distance. The window
holds what the clip holds when the line passes on it. With no contact that has a flight either
side the line is reported as not read and counts for neither.

**Reported, deciding nothing.** How many contacts sit on a boot, a head and the body, how many no
event lists, how far the ball is drawn off the tracking, and the other lines of
`check_realism.py`, which are the motion sheet's and are read under its deviation of this date.

**No leak.** Every constant of the contacts was set on 1996435, on the clip and on that match's
first two windows, or comes from the source it cites. `render3d_contacts.py` read the whole of
1925299 for its counts with tracking frames 44204 to 44300 left out, and no constant was set on
that reading. The window's arrays are written once, to `confirm_arrays_contacts.npz`, and no
constant is changed after they exist.

**Stopping.** One build and one reading. A fault found afterwards is written in a dated file
beside this sheet before any rerun, and both readings are given.

**Failure.** The line fails on the window. It is reported as it comes, with the contacts that
fail, and nothing is retouched to make it pass.

**Exploratory, and said so.** The clip's reading is exploratory, since the contacts were built on
it. One window holds a handful of contacts and says nothing of the rest of either match.
