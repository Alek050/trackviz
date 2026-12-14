# Deviation from the motion sheet, 20 November 2026

Written before the clip and the second window are built again. The sheet is
`render3d_motion.prereg.md`, and its reading of the second window stands as the confirmatory one
for the code it names.

## What was seen

Watching the clip, Jaime asked why the goalkeeper "sigue colapsando". Measured on the clip's
arrays (`clip_arrays_motion.npz`), a joint of a drawn body lies more than 5 cm under the turf on
35 of 4,202 body-frames: the goalkeeper's right knee 9, 14 and 25 cm under it on pose frames 174
to 176 and a hip 4 to 7 cm under on 177 to 179, Klimala on 182 to 184 as he falls, Lolley on 8 and
9, and one body with no pose on 26 frames. No check of the sheet reads a body under the turf.

## The cause

`Avatar.ground` put the lowest point of a body's boots on the turf. A body that goes down on a
knee or a hip with its boots off the turf was lowered until a boot touched, which sank the rest of
it.

## What changes

- `Avatar.ground` rests a body on its lowest point, boots or not; a part within `FLIGHT_SOLE_M`
  under the soles is the pose's noise and bears no weight. The change can only raise a body.
- `Avatar.flight` counts a body resting on another part than a boot as supported, so going to
  ground is no flight.
- `check_realism.py` gains one line, the deepest vertex of a drawn body under the turf. Its
  threshold is set on the clip after its measure was seen, so it is exploratory.
- The sheet's check 7 bounds the lowest boot of every body at 10 cm over the turf. A body that
  rests on a knee or a hip has its boots up by right, so that line may now fail on a body gone to
  ground. Its verdict stays as the sheet reads it, and the same bound over the bodies that rest on
  their boots is printed beside it.

## A second change, after the clip was built on the first

With the bodies resting on their lowest point the goalkeeper no longer sinks, and one jump
shows: his pelvis drops 32 cm between pose frames 176 and 177. The pose has his right knee level
with his pelvis from frame 176, the drawn thigh stays vertical through it and turns 124 degrees
in one frame, 3,089 degrees a second. Over the clip's 3,374 steps between two measured frames, the
drawn thighs turn at up to 1,056 degrees a second round its three kicks and the shins at up to
1,166, and 8 steps of each pass 1,500, on Lolley (frames 8 to 11), the goalkeeper (177, 186),
Klimala after his shot (179 to 186) and one more body (29), none a kick
(`render3d_limbs.py` on the arrays of that build; `render3d_ground.py` for the goalkeeper).

- Tried: the fit holding every thigh, shin, upper arm and forearm under 1,500 degrees a second in
  space between two frames, as it holds the trunk, over the fastest a kick of the clip draws and
  under every step named above.
- Measured on the clip and withdrawn. The drop between frames 176 and 177 fell to 15 cm, and the
  goalkeeper's pelvis then moved 46 cm on frame 183 and 36 cm on 185, inside the frames the pose
  does not resolve; the ball came within 9.4 cm of a body on frame 179, and the fastest turn of a
  shoulder or hip line rose from 650 to 710 degrees a second. Nine of the twelve lines passed,
  against ten with the first change alone. The code keeps the first change only.

## What is read again

The clip, read again on the first change (`docs/render3d.md`, "The bar, as checks"), and the
second window a second time, on 21 November with Jaime's OK. Both readings of the window are side
by side in `docs/render3d.md`, "A second window": the sheet's ten lines pass in both, one of them
moves by a point, and the first reading stays the confirmatory one.
