# Preregistration: a body against itself, read on a second window

Fixed before the second window is built with this line. Its sha256 goes to the decision register,
beside those of the code it names.

**Question.** At Klimala's shot in 1996435 his legs passed through one another as drawn, and no
line of `docs/prototypes/viewer3d/check_realism.py` read a body against itself. A line that does,
and a fit that keeps a body's own legs apart, were built on that clip (tracking frames 28130 to
28206) and on the first two windows of that match. Does a drawn body keep its legs out of one
another over another passage of play, with nothing retouched?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under brief 19,
written before the line was read on the window.

**The window.** Match 1925299, tracking frames 44214 to 44290, the window of
`render3d_motion.prereg.md`, chosen there by a rule on the events alone.

**What is run.** `python docs/prototypes/viewer3d/check_realism.py --window 1925299 44214 44290
--save docs/prototypes/viewer3d/confirm_arrays_self.npz`, once, on the code as it stands when
this sheet is hashed: `src/trackviz/avatar.py`, `src/trackviz/ball.py`,
`src/trackviz/viewer/data.py` and `docs/prototypes/viewer3d/check_realism.py`, each with its
sha256 in the register, in a commit made before the build.

**The line and its threshold**, as `check_realism.py` holds them (`SELF_M`, `SELF_BANDS`). On the
skin of each body as drawn, measured or estimated, `trackviz.avatar.Avatar.through` reads how
deep a vertex of one leg lies under the surface of the other: behind the other leg's nearest
vertex along its normal, with that leg's skin winding once round it, the open rim at the hip left
out. The line judges the feet, the shins and the knees, the skin within 8 cm of the knee joint at
rest, and passes when no body of the window reads over 2 cm.

**Where they come from.** They were written in the decision register after the clip was read and
before any other window was. Over the clip's 3,396 measured bodies as the earlier code drew
them, 45 read over 2 cm up to the knees and 232, 703 and 1,031 in the three quarters of the
thigh above them, where the inside of one thigh presses on the other at every stride, which is
not what Jaime saw: "sus rodillas se atraviesan" (`render3d_self.first.txt`). The 2 cm is half an
ankle's radius. Made-up bodies in which no leg crosses read under 2 mm, at rest, a leg swung 10
degrees out or 13 in and a knee folded 150 degrees (`tests/test_avatar.py`), 98.7% of those
measured bodies read under it, and the tail above it has no gap up to 5.9 cm.

**What the model does with the same bodies.** The fit and the planting hold apart spheres set
along each thigh, shin and foot, each covering nine tenths of its stretch of skin, a shin's or a
foot's against every sphere of the other leg (`trackviz.avatar`, `_limbs`). The line reads the
skin itself, so it is no guard on the model's own bound. It can fail where the spheres stand
apart and the skin does not: at a knee pressed on the other thigh, two stretches no spheres
hold apart; on a body gone to ground, whose joints keep no bone at its length
(`docs/render3d.md`, "Decisions taken"); and on a body with no pose, whose stride is lent.

**The clip and the match's windows, when this sheet was hashed.** The line passes on the clip:
no body-frame of 4,202 reads over 2 cm, the deepest 1.1 cm, an estimated body at a knee
(`render3d_self.txt`), where the earlier code had 88, the deepest 5.9 cm on Klimala four pose
frames after his shot. Thirteen of the clip's fifteen lines pass, each kick a line of its own.
The two that fail are Hollman's pass, as before, and the ball 10.3 cm from the goalkeeper's body
on one pose frame, 0.2 cm inside its bound. On the first two windows of the whole match the line
passes, the deepest 0.0 and 0.6 cm over 29,480 body-frames each
(`docs/prototypes/viewer3d/check_realism_built.txt`), where the earlier code had 329 and 363 over
2 cm.

**How it is read.** The line passes or fails as a whole, and the check prints its deepest body
with its player, its pose frame and its band, how many body-frames read over 2 cm and how many
of those are measured. The window holds what the clip holds when the line passes on it.

**Reported, deciding nothing.** The share of body-frames over 2 cm up the thighs, and the other
lines of `check_realism.py`, which are the motion sheet's and the contacts sheet's and are read
under the motion sheet's deviation of this date.

**No leak.** The bands, the 2 cm, the spheres and their weights were set on 1996435, on the clip
and on that match's first two windows, or come from the source they cite (Bogo et al. 2016). No
check of this line has read a frame of 1925299. The window's arrays are written once, to
`confirm_arrays_self.npz`, and no constant is changed after they exist.

**Stopping.** One build and one reading. A fault found afterwards is written in a dated file
beside this sheet before any rerun, and both readings are given.

**Failure.** The line fails on the window. It is reported as it comes, with the bodies that
fail, and nothing is retouched to make it pass.

**Exploratory, and said so.** The clip's reading and the two windows' are exploratory, since the
line and the fit were built on them. One window of 191 pose frames says nothing of the rest of
either match.
