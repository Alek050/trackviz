# Preregistration: a stride for the bodies with no pose

Fixed before any body with no pose is dressed. Its sha256 goes to the decision register.

**Question.** A body the pose does not resolve stands in one stance while the tracking moves it
(`docs/render3d.md`, "every player moves"). Dressed frame by frame in the measured bodies of this
data that best match how it moves, does it come closer to the body the pose would have given than
that stance does, and does it move as a measured body moves, on the clip and on the second
window?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under brief 8,
written before this sheet.

**Seen before fixing.** Read with no body dressed, on the clip's kept arrays and on the pose and
the tracking of the two pose matches, the second window's own pose frames left out. The clip has
806 body-frames with no pose of 4,202, in 10 stretches of 10 players, 77 pose frames at the median
and 14 to 191; nine run to an end of the clip and one lies between two measured frames, Klimala's
as he runs at 2 to 5 m/s. 725 of them move under 2 m/s, 75 at 2 to 4, 6 at 4 to 6 and none
faster. The two matches hold 1,529,748 and 1,571,554 measured bodies on the pitch, 99.8% and
99.9% of them in runs of 25 pose frames or more; from 6 to 8 m/s those runs hold 820 and 1,331 s,
from 8 m/s 15 and 83 s, and every one of the 62 players has such a run at 6 m/s or more. Of the
clip's measured body-frames at 2 m/s or more, the faster boot moves against the tracked point at
a median 0.94 of the body's speed and under a quarter of it on 5.0% of them, and over a whole
second of them it reaches 0.70 at the least, on each of 1,499 overlapping seconds. Over the
bodies with no pose, which stand, those are 0.04 and 79.0%, and over a whole second a median of
0.04 and at most 0.57, on 33 seconds, the highest where a standing body eases into a measured
frame.

**The library.** Every measured body of the two pose matches in a run of 25 pose frames or more of
its player, its 29 joints moved onto its tracked point as the viewer moves them, with the
provider's uncertainty of each joint. Nothing from outside these matches, and nothing read from
the tracking's detection flags or the camera's view: a body is in the library because the pose
file gives it joints, and has no pose because it gives it none.

**The method.** Frame by frame, as Jaime chose among three (the decision register, brief 8, stop
4). A body with no pose is matched on what the tracking alone says of it, where its point was 0.4
and 0.2 s before and will be 0.2 and 0.4 s after, four displacements in the plane. Every `period`
pose frames, or when a donor's run ends, the sixteen library bodies with the nearest
displacements are looked up (`scipy.spatial.cKDTree`), and of them the one whose joints lie
closest to the body's own on the frame before, the donor's or the measured body's, so a stride
goes on in phase. The donor in use is kept, and its run followed frame by frame, unless the new
one is nearer in displacements by a tenth or more. The donor lends its joints, set on the body's
tracked point and blended over six pose frames at a change of donor and into the first measured
frame after the stretch. They go through the fit, the flight and the planting of the measured
bodies, and the body stays flagged as estimated and drawn as such. A body the pose loses while
slower than `avatar.WALK_MPS` keeps the posture it was seen in for up to two seconds, as it does
now, so a player on the ground stays there.

**What is adjusted.** Twelve configurations, and no other number:

- the frame the displacements are read in and the donor is turned by. *Travel*, the direction the
  body moves, which is its speed and its turn, with a body slower than `avatar.WALK_MPS` turned to
  face the ball as an estimated body is now. Or *ball*, the direction of the ball from the body,
  with a tenth of the ball's distance, capped at 40 m, as a fifth feature, so the far end of that
  range weighs as a sprint's displacement over 0.4 s does. It adds where the ball is to the
  body's speed and its turn;
- the pool, any player of the two matches, or the body's own player wherever the library holds
  him;
- `period`, 5, 12 or 25 pose frames.

**Split.** Stretches of 77 pose frames, the clip's median, are covered in measured runs as if the
pose had not resolved them, 200 a match, 50 in each band of their mean speed (under 2, 2 to 4, 4
to 6, and 6 m/s or more), drawn with a fixed seed from the runs that hold one. A covered stretch
is dressed from a library without any body of its own player within 250 pose frames of it. The
configuration is chosen on one match's stretches and scored on the other's, both ways round, and
what ships is the configuration with the lowest pooled score.

**Main metric and how it is read.** d, the mean distance between a dressed body's 23 fitted
keypoints and the covered body's own, both on the tracked point, in centimetres, over the
stretches of the scoring match, pooled over the two folds. Its 95% interval comes from 1,000
bootstrap resamples of players, a player in a match being the unit. A stride cannot be told in
phase from the tracking, so d has a floor that no match goes under, and it is read against the
controls and never as an error of its own. The configuration ships when its interval against the
stance lies below 0. *Travel* with any player takes its place when the interval of their paired
difference contains 0, since it is what was decided in words and reads one thing fewer.

**Controls.** The stance of now, standing on the tracked point and facing the ball, the floor. A
library body taken at random and followed, which a match has to beat for the features to mean
anything. The body's speed alone, with no displacement before or after. And before the data, a
case with a known answer: a run of the library covered and dressed from a library that still
holds it, which has to give itself back, joint for joint.

**No leak.** `render3d_strides.py --report` prints, per fold, the match that chose and the match
that scored and fails if they are the same, and prints how many donors lie within 250 pose frames
of a stretch they dress, of the same player, and fails if any does. The second window's pose
frames are in no stretch.

**The bar on the windows.** `check_realism.py` reads "every player moves" on the bodies with no
pose that the tracking moves at 2 m/s or more, and passes when three things hold, each set on the
clip's measured bodies above:

- on at most 15% of those body-frames the faster boot moves against the tracked point at under a
  quarter of the body's speed, three times what the measured bodies do;
- over 90% or more of the whole seconds of them a boot reaches half the body's speed against the
  tracked point, which every measured second does and a standing body's median second is far
  from;
- of their steps on the turf at most 15% have no still boot point, the bound the measured bodies
  keep (`SLIDE_SHARE`).

The clip is built first and its reading is exploratory, its thresholds being its own. The second
window is read once more, its third reading, on a dated deviation from the motion sheet and
behind Jaime's OK; the three are given, and the first stays the confirmatory one for the motion.

**Reported, deciding nothing.** How far the dressed body faces from the covered one; the score by
speed band; how often the donor changes and how far a joint jumps at a change; the bodies with no
pose under 2 m/s; the library's time, memory and size.

**Stopping.** One pass of the twelve configurations and one report, then one build and one
reading of each window. A fault found afterwards is written in a dated file beside this sheet
before any rerun, and both readings are given.

**Failure.** No configuration's interval against the stance lies below 0, or none beats the
random body: the match adds nothing, the stance stays and the docs say so. "Every player moves"
fails on a window: reported as it comes, with nothing retouched to make it pass. A dressed body
passes its numbers and on the video slides or runs backwards: Jaime decides on the video, which
no number here overrules.
