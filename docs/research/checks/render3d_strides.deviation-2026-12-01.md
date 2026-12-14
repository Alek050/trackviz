# Deviation, 1 December 2026: what the review of the strides found

Written after the readings it corrects and before the check is changed, as the sheet's stopping
rule asks of a fault found afterwards; both readings are given. A verifier in a clean context
found each of these in `render3d_strides.prereg.md` against the code, and each was read again
here.

**The third thing "every player moves" asks.** The sheet reads the line on the bodies with no
pose that the tracking moves at 2 m/s or more, and words its third condition "of their steps on
the turf at most 15% have no still boot point". `check_realism.py` read it over every step of a
body with no pose, moving or not: 6% of 601 steps on the clip, and 5% of 794 on the second
window's third reading. As the sheet words it, over the steps where the body moves at 2 m/s or
more on both frames, the clip reads 4% of 47 steps on the turf, of 78 such steps, so the line
passes there by either reading. The second window's kept arrays stay behind Jaime's OK, so its
figure as the sheet words it is not read: its line stands on the first two conditions, and its
third is the reading over every step. The check reads the sheet's wording from here on and
prints the other reading beside it. The clip's measured bodies at 2 m/s or more have no still
boot point on 15.5% of 1,293 such steps: the bound the sheet takes from all the measured steps
is one the measured bodies sit at when they move.

**The measured bodies as drawn.** The deviation of 30 November says the second build left the
measured bodies as they were. Their fit is the same to the bit, which
`tests/test_avatar.py` pins. As drawn they are not the same: against the build whose bodies with
no pose stand, a measured body's joints lie a median 0.08 mm away, 1.16 mm at the 99th percentile
and 6.25 mm at most, its boots up to 6.93 mm, its lift off the turf the same on every
body-frame, and the ball as drawn up to 147.6 mm away with every touch on the same pose frame.
Two pieces of the build read every body: the basis of the pose correctives, and the second
planting, the one for the lent bodies, which runs over every row. Three of the clip's figures
moved with them, the boot at Hollman's pass from 9.1 to 9.0 m/s, the steps of a body on the turf
from 2,096 to 2,097 and their stillest boot point from 0.4 to 0.3 mm a frame. The second window's
third reading was given as of measured bodies "the same to the bit": its ten lines print as in
the second reading, and its bodies were never set side by side.

**What the report does not print.** "How far a joint jumps at a change" of donor is not printed;
the report prints how often the donor changes. The configuration that takes the best one's place
when their paired interval contains 0 is travel with any player looked up every 12 pose frames,
and the sheet names no period for it. The interval against the stance that the report prints is
of the configurations each fold chose, -1.33 cm [-2.00, -0.67]. The one that ships read after
the report, over the stretches of both matches: 0.96 cm nearer than the stance, [-1.49, -0.39],
7.56 cm nearer than a body taken at random and 6.03 cm nearer than the speed alone, exploratory.

**The case with a known answer.** In the travel frame it covers the 23 of the 40 picked
stretches that never slow under 2 m/s, each of which gives itself back; in the ball's frame all
40 do.

**The control on speed alone.** Where its donor's run ends between two lookups it follows a body
taken at random until the next one.

**The clip's readings.** The clip was built and read three times on this sheet: with the lent
bodies fitted beside the measured ones, with them fitted apart, and that build again for its
times, with the same lines as the second.
