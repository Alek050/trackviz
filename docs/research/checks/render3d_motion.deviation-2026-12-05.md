# Deviation from the motion sheet, 5 December 2026

Written before the clip and the second window are built again. The sheet is
`render3d_motion.prereg.md`, and its first reading of the second window stays the confirmatory one
for the code it names.

## What was seen

The first window of the whole match drew the ball up to 9.5 m across the turf and 6.9 m in height
off the tracking, where the clip draws it 1.74 m off at most. Three things made it, none of which
the clip or the second window holds: a header of the events was set against a boot, with the
tracking's ball 2.2 to 4.4 m up; a goalkeeper's punt is met when his leg swings, 0.26 s after the
tracking's ball has left; and a stretch with contacts no event lists was fitted as one flight
(`docs/render3d.md`, "The ball off the body"). And a boot was the convex hull of its foot, which
the touches and the feet on the turf are read on.

## What changes

- The contacts. A header of the events sits on the head, a goalkeeper's ball in his hands, any
  other touch of a ball the tracking has clearly up on the body at the ball's height, and a change
  of the tracking's ball that no event lists is a contact of the body it comes nearest. The ball
  sits on the side its velocity changes towards. A contact its own flights contradict is set again
  or, when no event holds it as a play, taken out (`trackviz.viewer.data.ball_as_drawn`).
- The sheet's check 1 reads each contact against the part the ball sits on: the boots, or the
  whole body at a touch in the air, as the sheet words it.
- The sheet's check 2 leaves out the same frames, the player at whose feet the ball is within 2
  pose frames of his touch. Between two touches of a boot the ball is drawn round that player's
  own body where its flight would enter it, and those frames are off its flight.
- The sheet's check 6 reads a kick that comes off the head, the hands or the body against its
  event alone, within the same 3 pose frames, since it has no striking boot.
- The boots have a shape, the foot's own surface with a sole (`trackviz.avatar`), so checks 1, 7
  and 8 and the line of the bodies with no pose (`render3d_strides.prereg.md`) are read on them.
- The fit of a flight is never clearly up where the tracking has the ball on the turf, and a
  body the flight still enters weighs more until it does not (`trackviz.ball.fit`).
- No threshold of the sheet moves.

One line is new and has a sheet of its own, fixed before this build
(`render3d_contacts.prereg.md`).

## What is read again

The clip and the second window, once each, on the code whose hashes the decision register holds
beside this file's. It is the window's fourth reading, and the four are given side by side in
`docs/render3d.md`, "A second window"; the first stays the confirmatory one for the motion sheet,
and this one is the confirmatory reading of the new line alone.
