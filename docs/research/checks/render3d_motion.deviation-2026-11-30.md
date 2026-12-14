# Deviation from the motion sheet, 30 November 2026

Written before the clip and the second window are built again. The sheet is
`render3d_motion.prereg.md`, and its first reading of the second window stays the confirmatory one
for the code it names.

## What was seen

The sheet's check 7 bounds the lowest boot point of every body at 10 cm over the turf. A body
rests on its lowest point since `render3d_motion.deviation-2026-11-20.md`, so one that goes down
on a knee or a hip has its boots up by right, and the clip fails the line by its wording on 49
body-frames. Its highest boot stands 27.0 cm over the turf on a body gone to ground and 9.4 cm
over the bodies that rest on their boots (`docs/render3d.md`, "The bar, as checks").

## What changes

- The verdict of "a runner leaves the turf" reads the 10 cm bound over the bodies that rest on
  their boots. A body rests on another part when its lowest vertex lies more than 2 cm under its
  lowest boot point, the set `check_realism.py` has counted and printed since 20 November. The
  share of runners off the turf is read as the sheet reads it.
- The sheet's own wording, the bound over every body, is printed beside it with a PASS or FAIL of
  its own, so both readings are given wherever the line is read.
- No threshold moves. The 10% of the runners, the 10 cm and the 2 cm are the sheet's and the
  code's.

Jaime chose a dated deviation over a reworded sheet (decision register, 29 November).

## What is read again

The clip and the second window, on the code that gives the bodies with no pose a stride, whose
own sheet is fixed before that build. It is the window's third reading, behind Jaime's OK as the
sheet keeps its arrays. The three are given side by side in `docs/render3d.md`, "A second window",
and the first stays the confirmatory one.
