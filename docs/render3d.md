# The 3D render: what it has to look like

The 3D viewer rebuilds a passage of play from SkillCorner's tracking and body pose. Played back, it
has to pass for the match itself, close enough to cut an advert from, as a match looks in the FIFA
video games, with the nuances below. This file owns that goal: what it asks, what stays out, the
checks that say whether a clip meets it and where the clip stands. The viewer's design is in
`architecture.md`, "The 3D viewer", which points here for the goal.

## The goal

Everything on screen comes from the data, and it has to move as football moves: built on the
tracking, with the realism and the timing that make it pass for the real clip.

- **The ball** flies, bounces and rolls as a football does: it slows in the air, loses speed at
  each bounce, lands on the turf and never gains speed with nothing touching it.
- **The strike**: the boot reaches the ball on the frame the ball leaves, moving as fast as a boot
  that sends a ball at that speed.
- **The players** run with a flight phase, jump for a header, plant a foot that then stays put, and
  never pass through one another or through the ball.
- **Playback** runs at match speed, with no hitch, on a dedicated graphics card and on an
  integrated one.
- **The camera** can travel through the play at the players' height, along angles no broadcast
  camera has, as Amazon's Prime 360 replays of the NBA do, taken for their look, which flows as a
  video game does. Their arena and crowd stay out.
- **The picture** grounds every body on the turf: sharp shadows, a turf with relief, boots with a
  shape.

The viewer stays a tactical tool. A coach reads space in it, so realism never costs that reading.

## What stays out

- **The stadium.** No stands and no crowd, which would distract from the analysis and take away the
  sense of space. The pitch keeps its low boards and its dark surround.
- **Hair, skin tone and faces.** Every player is the same neutral body, since a real player drawn
  with the wrong skin tone would be a serious mistake. Identity comes from the kit, the number and
  the name on the shirt.
- What the rest of the repository already keeps out: anything estimated is told apart from what is
  measured, every size is real, and nothing audits the provider's data.

## The bar, as checks

`python docs/prototypes/viewer3d/check_realism.py` prints each of these for a window, with its
threshold and PASS or FAIL, the clip by default: Klimala's goal in 1996435, 191 pose frames at 25
fps and 22 players. The third column is what the motion has to do, and the last what the clip
does.

| what the clip has to show | how it is read | asked | the clip |
|---|---|---|---|
| the ball meets the body at each touch | its centre against the nearest point of the part it sits on, the boot or the body in the air | within 2 cm of a radius, 11 cm | 12.0 cm at 7 touches |
| the ball never passes through a body | its centre against every body as drawn, but the player at whose feet it is | no frame | fails on 1 of 191, 10.3 cm from the goalkeeper on the ground |
| a ball nothing touches never speeds up | its speed across the turf within a flight | a gain of 0.05 m/s at most | 0.001 m/s over 6 flights |
| a bounce takes speed off the ball | its speed either side of a bounce | none faster after it | 8.9 to 5.4 m/s at the first of 3, the next two unchanged across the turf |
| a bounce lands on the turf | the ball's centre at the bounce, in the flight's closed form | a radius over the turf | all 3, and on the page, which draws the flight |
| the ball comes off the body | at each contact with a flight either side, the change of its velocity between the two, the angle of that change to the way out of the body, and in the air its centre against the toucher's own body 2 pose frames either side | 1.0 m/s or more, under 90 degrees, and a radius less 0.5 cm | 5.2 m/s at the least and 12.1 at the median over 5 contacts, 61 degrees at the most, 12.0 cm at the one in the air |
| the touch falls on the strike | a kick's touch against the provider's event | within 3 pose frames | 1 before, 2 before and 1 after |
| the striking boot moves like one | its fastest point the way the ball leaves, against the speed the ball leaves at plus 0.65 of the speed it came at, over 1.65 | no slower | 9.2 against 10.4 m/s at Hollman's pass, 9.6 against 9.2 at Lolley's, 14.3 against 10.7 at Klimala's shot |
| a runner leaves the turf | the lowest boot point of the bodies at 4 m/s or more | 10% of them or more off it, and no boot of a body that rests on its boots over 10 cm | 31% of 792; the highest boot 9.4 cm over the bodies that rest on their boots, and 31.4 cm on a body gone to ground |
| a boot on the turf stays put | steps of a body on the turf where no point of a boot under 2 cm is still | 15% at most | 12% of 2,106 |
| no body thrashes | the fastest turn in space of a shoulder or hip line as drawn | 900 degrees a second at most | 545, with 99% of steps under 373 |
| no body lies under the turf | the deepest vertex of a body as drawn | 3 cm at most | 2.0 cm, none of 4,202 body-frames deeper |
| no body passes through itself | how deep a vertex of a foot, a shin or a knee lies under the skin of the body's other leg, as drawn | 2 cm at most | 1.1 cm, none of 4,202 body-frames deeper |
| every player moves | the bodies with no pose that the tracking moves at 2 m/s or more: their faster boot against the tracked point, as a share of the body's speed, and their steps on the turf | under a quarter on 15% of them at most, half reached over 90% of their whole seconds or more, and 15% of the steps at most with no still boot point | 4% of 81, each of 33 seconds, and 4% of their 48 steps; over every step of a body with no pose, moving or not, 6% of 611 |

Thirteen of the clip's fifteen lines pass, each kick a line of its own. Hollman's pass fails: his
boot moves the ball's way at 9.2 m/s where a ball that came at 1.6 and leaves at 16.1 asks 10.4,
the largest ball-to-foot speed ratio reported being 1.65 for a ball at rest (Kellis & Katis 2007)
and a ball already moving that way asking more of the boot. The other failure is one pose frame
of the goal, 179, where the ball passes the goalkeeper on the ground with its centre 10.3 cm from
his body, 0.2 cm inside the bound, on a frame the pose does not resolve him on. It came with the
trunk's turn, which draws him otherwise there; the turn is kept and the frame declared. The height
of the boots is read over the bodies that rest on them, since one that rests on a knee or a hip has
its boots up by right, on 40 body-frames of the clip; by the sheet's own wording, which bounds every
body's lowest boot at 10 cm, the line fails, and the check prints that verdict beside it
(`research/checks/render3d_motion.deviation-2026-11-30.md`).

A body is read against itself on its own skin, as drawn: how deep a vertex of one leg lies under
the surface of the other, with that leg's skin winding once round it
(`trackviz.avatar.Avatar.through`). The line judges the feet, the shins and the knees and leaves
the thighs out, since the inside of one presses on the other at every stride, on 27% of the
clip's body-frames by over 2 cm. Fitted to the joints alone the legs cross: 88 body-frames of
the clip read over 2 cm, 45 of them measured, the deepest 5.9 cm on Klimala four pose frames
after his shot (`research/checks/render3d_self.first.txt`), the reading the line's bands and
its 2 cm were set on, which a sheet fixes (`research/checks/render3d_self.prereg.md`).

The striking boot is as fast as the pose has it. Over the 27 kicks off a boot of the first two
windows of the whole match, the provider's own foot joints, with no filter at all, reach the
speed the ball asks at 5, a median 0.88 of it; under the five-frame filter the legs keep round a
kick they reach it at 2, and the boot as drawn at 3, a median 0.83
(`research/checks/render3d_boots.txt`). With no filter the pose's single-frame spikes would show
on the leg, and the gap that is left is not in the pose at 25 frames a second.

19.2% of the clip's body-frames have no pose, a tenth of them at 2 m/s or more. Such a body is
lent the joints of a measured body of the two pose matches that moved as the tracking moves it,
matched frame by frame (`trackviz.strides`), and the last line reads whether it then moves as a
body does. Its three thresholds were set on the clip's measured bodies before any body was lent
a stride (`research/checks/render3d_strides.prereg.md`): of the measured body-frames at 2 m/s or
more the faster boot moves against the tracked point at under a quarter of the body's speed on
5.0%, and reaches 0.70 of it at the least over every whole second, where a body that stands and
is slid across the turf reads 79.0% and a median of 0.04. The lent bodies move their limbs
against the root less than the measured ones do below a run: on the clip a median 0.32 m/s
against 0.36 under 0.5 m/s, 0.37 against 0.51 at 0.5 to 1, 0.42 against 0.63 at 1 to 2 and 0.85
against 0.83 at 2 to 4, and on the second window 0.12 against 0.47, 0.55 against 0.98 and 0.77
against 0.85 over the same three paces from 0.5 m/s. What a lent body shows is how a footballer
moves at that speed and turn, and it stays drawn as estimated.

The line on the turf is not on the sheet, and its threshold is set on the clip
(`research/checks/render3d_motion.deviation-2026-11-20.md`). A body rests on its lowest point,
boots or not (`Avatar.ground`): set down by its boots, a goalkeeper who kneels with his boots
raised has his knee 25 cm under the pitch.

Two readings do not find a kick, and the checks avoid them. The boot nearest the tracking's ball
is the standing foot's at two of the clip's three kicks, and a touch placed by it falls 2 to 3
pose frames before the provider's event, since the tracking's ball is never within 0.67 m of a
boot at a kick. And a runner's stride swings a boot as fast as a kick does, so the peak of a
boot's speed does not tell the two apart. A kick is the boot that moves fastest the way the ball
leaves.

The page draws what the check reads. It opens at match speed and draws the ball from its flight:
of 1,200 instants between pose frames, on the 1,129 a flight covers its centre sits on
`trackviz.ball.Flight.at`, on the rest on its samples joined by lines, and at the three bounces
its underside is on the turf (`prototypes/viewer3d/check_page.py`). What the picture has to show
has checks of its own, below. Each boot is its foot's own surface with a sole, and the touches,
the feet on the turf and the offside line are read on it (`trackviz.avatar`).

Looked at up close on the page, in the close-ups `check_page.py` takes, the ball sits against
Hollman's boot at his pass and the goalkeeper crouches before the goal. On six of the pose
frames 178 to 184 the pose does not resolve the goalkeeper, his shoulders 2 to 23 cm apart for
a median of 36, so what is drawn there bridges the frame he goes down and the frame he gets up.
The check reports one thing it does not count: the ball overlaps the player at whose feet it is
on pose frames 92, 144 and 175, its centre 0.4, 0.9 and 7.0 cm from his body, within two frames
of his touch. Whether a kick's follow-through and a fall after a shot pass for the match is read
on the footage, by eye, on the clip's video.

The thresholds that no source gives were set on the clip, after its measures were seen, so the
clip's own passes are exploratory, and the more so as the table is the last of its many builds. A
measured body is drawn the same to the bit with or without the bodies lent a stride
(`tests/test_avatar.py`). A sheet fixes the thresholds and the code before a second window is built
(`research/checks/render3d_motion.prereg.md`).

## The picture, as checks

`python docs/prototypes/viewer3d/check_picture.py` reads the first three off the clip's page, each
from the page's own state or from two stills of one frame that differ in one piece, and
`check_frames.py` the last. No source gives their thresholds: each was written here before its
piece was built, from what it has to make true, and they are read on the clip alone, so its
passes are exploratory.

| what the picture has to show | how it is read | asked | the page |
|---|---|---|---|
| a shadow as sharp as the screen | the shadow map's texel on the turf against the turf one screen pixel covers across the view at the ball, at 1920 by 1080, on the clip's frames in the broadcast, tactical, behind-goal and line cameras; the player's view and the free camera are not bound | no larger on the high level, twice at most on the light one | 0.51 of a pixel from the broadcast camera, 0.40 from the tactical one, 0.90 from behind the goal and 0.63 along the line; on the light level 1.01, 0.79, 1.80 and 1.26 |
| a boot that meets the turf | the turf within 5 cm of a planted boot with the contact shade against without it, and the turf over 40 cm from every boot | 15% darker or more by the boot, 1% at most away from it | 48% darker by the boot, 0.0% away from it |
| a turf with relief up close, quiet from the stand | the contrast of a square metre of plain turf, its luminance's standard deviation over its mean, with the relief against without it, from 3 m and from the broadcast camera | three times or more from 3 m; from the broadcast camera 1.5 times at most, the mean colour within 2 of CIEDE2000 | 3.2 times from 3 m; 1.00 times from the broadcast camera, the colour 0.00 away |
| playback with no hitch | the frame intervals of 6 s of playback per level and card, four runs each, against the page built without the picture's pieces on the same day (`check_frames.py`) | the high level misses no more frames than that page on the dedicated card, and the light one fewer than it on the integrated card | not settled: the reading does not tell the levels apart, and the integrated card is unread |

A texel under a pixel means the map is never what blurs a shadow's edge. The contact shade and the
relief are each asked two ways, since a piece that grounds a boot or textures the turf must not
darken the pitch or flicker from the stand, where a coach reads space. On the turf the page draws
no bloom, since one that took only what is brighter than a white line in full light still added 15
of 255 round a glint, and nothing on a pitch by day gives off light. The black pitch is drawn as
light on the dark, so there its markings, the goals and the bodies' edges glow.

The playback's reading does not decide. With the screen's vsync on the dedicated card, in the window
the check opens, the page built without the picture's pieces skips 46 to 57 refreshes in 6 s, the
high level 45 to 60 and the light one 63 to 78, four runs each, none of them waiting over 50 ms and
none held by the CPU: all three play at some 50 frames a second whatever they draw, so the window
sets the pace and the levels are not told apart. With no vsync, as the reading was first set, every
one of them stalls, that page for up to 2.4 s and the high level for up to 3.6 s, which is the
reading's own doing; the reading with vsync was added once those stalls were seen. The page on
integrated graphics is unread.

## A second window

The other pose match's goal, 1925299, tracking frames 44214 to 44290: a carry and two kicks, the
second a cross that goes in, chosen by a rule on the events and read once with nothing retouched.
All ten of its lines pass, each kick a line of its own, so it holds what the clip holds:
confirmatory, on its sheet. That reading is of the code the sheet names, in which a body was set
down by its boots. The window is read a second time on the code as it is, a body resting on its
lowest point (`research/checks/render3d_motion.deviation-2026-11-20.md`): the ten lines pass
again and one moves, the steps of a boot on the turf, by a point; three of its body-frames rest
on another part than a boot, none with a boot over 10 cm, and the line on the turf passes at 2.0 cm.
It is read a third time with its bodies with no pose lent a stride, 1,100 body-frames of 8 players,
on a deviation dated and approved before that build
(`research/checks/render3d_motion.deviation-2026-11-30.md`). The ten lines print as in the second,
with no comparison made of its bodies one by one, and "every player moves" passes where it has most
to read, 26.2% of the window's body-frames having no pose and 63% of those moving at 2 m/s or more.
Its third condition reads 7% of the 457 steps of the bodies that move, as the sheet words it, and 5%
of 794 over every step of a body with no pose, the population the check counted until the kept
arrays were opened once more, on a deviation approved first
(`research/checks/render3d_strides.deviation-2026-12-01.md`). The first reading stays the
confirmatory one for the motion. For the bodies with no pose this is the line's one reading on a
window that set none of its thresholds, which its sheet fixed on the clip's measured bodies before
any body was lent a stride (`research/checks/render3d_strides.prereg.md`).

It is read a fourth time with the ball off the body and the boots with a shape, once, on a sheet
and a deviation hashed before that build (`research/checks/render3d_contacts.prereg.md`,
`research/checks/render3d_motion.deviation-2026-12-05.md`). The new line passes on its 10
contacts, every one on a boot: the ball's velocity changes by 1.4 m/s at the least, and by no
more than 59 degrees from the way out of the body. It is the line's confirmatory reading, on a
window that set none of its numbers, and it reads less than was predicted. The window's contacts
are 4 touches of the events and 7 of the carry, where the earlier readings had 15 touches, and
none is off a head: the header those readings took from a turn of the tracking's ball, which no
event lists, is no contact in this one, so the line says nothing here of a ball off a head. The
other twelve lines pass as before.

It is read a fifth time with the body's fit to the pose, once, on a sheet and a deviation hashed
and committed before that build (`research/checks/render3d_self.prereg.md`,
`research/checks/render3d_motion.deviation-2026-12-06.md`). The new line passes: no body-frame
of its 4,202 has a foot, a shin or a knee over 2 cm under the skin of its other leg, the deepest
0.0 cm. It is the line's confirmatory reading, on a window that set none of its numbers, and the
other thirteen lines pass. The window holds 8 touches and 7 contacts, since a touch of the carry
the tracking shows no push for is no contact on this code, and its bodies turn slower at their
fastest, 401 degrees a second. One thing moves against it: three body-frames rest on another
part than a boot and one has a boot 29.1 cm up, so by the motion sheet's own wording, which
bounds every body's lowest boot at 10 cm, the runner's line fails here as it does on the clip.

| check | read once, on the sheet's code | read again, a body resting on its lowest point | read a third time, the bodies with no pose on a stride | read a fourth time, the ball off the body and the boots with a shape | read a fifth time, the body's fit to the pose |
|---|---|---|---|---|---|
| the ball meets the body at each touch | 12.0 to 12.6 cm at 15 touches | the same | the same | 12.0 cm at 11 touches | 12.0 cm at 8 touches |
| the ball never passes through a body | none of 191 frames | the same | the same | the same, and none on the toucher's own body | none, and 2 frames on the toucher's own body |
| a ball nothing touches never speeds up | 0.000 m/s over 15 flights | the same | the same | 0.000 m/s over 11 flights | 0.001 m/s over 8 flights |
| a bounce takes speed off the ball | none faster after it, of 10 | the same | the same | none faster after it, of 9 | none faster after it, of 7 |
| a bounce lands on the turf | all 10 | the same | the same | all 9 | all 7 |
| the ball comes off the body | not on the sheet | not read | not read | 1.4 m/s at the least and 3.1 at the median over 10 contacts, 59 degrees at the most, none in the air | 1.2 m/s at the least and 3.4 at the median over 7 contacts, 73 degrees at the most, none in the air |
| the touch falls on the strike | 1 pose frame before the event at both kicks | the same | the same | the same | the same |
| the striking boot moves like one | 11.5 against 8.5 m/s, and 9.8 against 9.4 | the same | the same | 11.6 against 8.5, and 9.9 against 9.4 | the same |
| a runner leaves the turf | 34% of 2,356 body-frames at 4 m/s or more, the highest 9.4 cm | the same | the same, by the sheet's wording too | the same | 34% of 2,356, the highest 9.4 cm over the bodies that rest on their boots; by the sheet's wording it fails, 29.1 cm |
| a boot on the turf stays put | 12% of 1,651 steps | 11% of 1,647 | 11% of 1,647 | 11% of 1,658 | 10% of 1,660 |
| no body thrashes | 640 degrees a second, with 99% of steps under 353 | the same | the same | the same | 401, with 99% of steps under 319 |
| no body lies under the turf | not on the sheet | 2.0 cm, none of 4,202 body-frames deeper | the same | the same | the same |
| no body passes through itself | not on the sheet | not read | not read | not read | 0.0 cm, none of 4,202 body-frames over 2 cm |
| every player moves | not on the sheet | not read | 5% of 696 body-frames under a quarter of the body's speed, each of 535 seconds reaching half, and 7% of their 457 steps with no still boot point; over every step of a body with no pose, moving or not, 5% of 794 | 5% of 696, each of 535 seconds, and 8% of their 451 steps; over every step, 6% of 783 | 5% of 696, each of 535 seconds, and 7% of their 460 steps; over every step, 5% of 801 |

It says nothing of the rest of either match, and one thing in it no check reads. One touch moves
the ball 2.63 m off the tracking, the furthest of the window's contacts, and the drawn ball goes
to the boot.

## Two windows of a whole match

The first two windows of 1996435 as the campaign builds them, tracking frames 10 to 1082 and
1,340 pose frames each, read by `check_realism.py --built` off their binaries
(`prototypes/viewer3d/check_realism_built.txt`). They set no threshold and their passes are
exploratory, and they are the first windows longer than a clip that every line is read on.

| check | the first window | the second |
|---|---|---|
| the ball meets the body at each touch | 12.0 cm at 34 touches | 11.9 to 12.2 cm at 62 |
| the ball never passes through a body | none of 1,340 frames | none |
| a ball nothing touches never speeds up | 0.012 m/s over 25 flights | fails, 0.118 m/s on one of 58 flights |
| the ball comes off the body | 1.2 m/s at the least over 23 contacts, 72 degrees at the most | fails at one of 57 contacts, the ball 10.0 cm from the body it comes off |
| the kicks | 7 of 16 pass | none of 19 |
| no body lies under the turf | none under it | 2.0 cm, none of 29,480 body-frames over 3 cm |
| no body passes through itself | 0.0 cm, none of 29,480 body-frames over 2 cm | 0.6 cm, none over 2 cm |
| no body thrashes | 489 degrees a second | 730 |
| drawn off the tracking, across the turf and in height | 6.58 and 1.94 m at most | 4.38 and 2.13 m |

The bounces, the runners off the turf, the boots that stay put and the bodies with no pose pass
in both windows. Of the 9 lines that fail in the first window and the 21 in the second, 28 are
kicks. At 24 of them the striking boot is slower than its ball asks, 8 of the 10 kicks off a
boot in the first window and 16 of the 17 in the second, on bodies measured round every one of
them but Cox's punt, and at 7 the touch falls 4 or 5 pose frames from its event, four of those
with nothing else failing; at three of the kicks off a boot among them the pose's own boot is
at its fastest that far from the event (`research/checks/render3d_boots.txt`). The declared
failure of Hollman's pass is the rule over a stretch of a match, where the clip and its second
window pass four kicks of five. Two lines of the ball fail in the second window, by one case
each: a lofted pass that gains its 0.12 m/s at the end of its flight, and Barnett's body 0.5 cm
inside the bound where the ball comes off him. Without the legs held apart, 329 and 363
body-frames of these windows have a foot, a shin or a knee over 2 cm under the other leg, and
without a body set down again across the join of two builds 14 of the second's lie over 3 cm
under the turf, every one an estimated body on the pose frames where two builds are eased into
one another (`prototypes/viewer3d/check_realism_built.first.txt`;
`trackviz.viewer.page.join`).

## What holds, and what it costs

A foot in stance stays where it is: the stillest point of a boot of a body on the turf moves a
median of 0.3 mm a frame. The ball sits against the boot that strikes it, and between two
contacts it is one flight: where the tracking brings the ball down in a straight line for a
second before it comes off Alagich, the drawn ball takes the arc gravity asks, 1.52 m over the
tracking at its top. It has two costs. The fit puts each keypoint a median of 2.95 cm from the
provider's joint, and 13.55 cm at the 95th percentile. And the ball is drawn a median of 1.04 m
and at most 1.75 m off the tracking across the turf: it sits on the boot that kicks, which at a
kick stands further from the tracking's ball than the standing foot. It overlaps the body of the
player at whose feet it is on 3 frames, within two frames of his touch, which the check reports
and does not count, and between two touches of a player's boots it is drawn round his own feet,
off its flight, where the flight would enter them.

## The ball off the body

The ball has to come off the player, off his head at a header even where that means moving the
tracking's ball, and never pass through him; at a shot it leaves the boot struck, and does not look
as if it simply sped up.

The tracking's ball says which way a ball came off a body and how high, and does not say when.
It turns before the boot does: at Klimala's shot on tracking frame 66.4, where the event and the
pose's boot are at 69 and 69.6, and at Cox's punt in the same match on 135.8 against 137 and
138.4, a quarter of a second in which a ball at that speed is metres away. The two products keep
their own clocks, and the drawn ball leaves when the leg swings. Its velocity either side of a
frame is read clear of the frames the provider's filter spreads a touch over, and what a free
ball does on its own, slowing along its way, is taken out (`trackviz.ball.changes`, `contact`,
`push`). A kick keeps its event's frame and the boot that swings; the ball sits on the side its
velocity changes towards. A kick the provider marks as a header sits on the head, a ball the
goalkeeper holds, one he wins inside his own area or ends up throwing, goes with his hands until
he lets go of it (`trackviz.viewer.data`, `holds` and `in_hands`), and any other touch of a ball
the tracking has clearly up sits on the body at the ball's height, unless the striking boot is
raised to it, a volley. A change of 4 m/s or more that no event lists is a contact of the
body the tracking's ball comes nearest, within 2.8 m across the turf or 3.7 m in the air of
where that player stands, what holds 95% of the events' kicks along the turf and 90% of their
headers in 1996435; with nobody that near it is the flight's own bounce
(`research/checks/render3d_contacts.txt`). On the two pose matches there are 5.7 and 5.9 such
changes a minute with the ball in play.

The flights then say whether each contact is one. One that changes the ball's velocity into the
body is set once more on the side its flights leave by; a reception, a touch of a carry or a
contact no event lists that still does, or that changes it by under 1 m/s, is taken out, and a
kick, a header or a goalkeeper's ball of the events always stays. The first two windows of the
whole match draw the ball 6.58 and 4.38 m off the tracking across the turf at most, and 1.94 and
2.13 m in height ("Two windows of a whole match"), the furthest along the flight of a
goalkeeper's punt, a kick by a body with no pose, which is met on its event's own frame since a
lent stride says nothing of when he kicked.

A contact moves the ball's centre and leaves the part of its spin that goes the way it leaves
(`trackviz.ball`). A flight that leaves every contact sliding, as a struck ball does, leaves
faster than a rolling ball arrived: a ball that rolls past a standing body at 3.2 m/s with
nothing touching it, set against his boot by an event, arrives at 3.3 m/s and leaves at 4.3, and
passes the line's first condition by construction. With the rim's speed carried through, that
ball leaves as it came, its flights show no change of a touch's size and it is no contact, so
the ball rolls on as tracked (`tests/test_viewer.py`); one struck back or across its way keeps
none of its roll, since the whole of it leaves a ball that came at 8 m/s and goes back at 12
with a backspin no kick gives, at 4.5 m/s a second later against the 5.8 of a struck ball
(`tests/test_ball.py` pins the two as equal). A boot's touch ends against that boot, turned off the
side asked where the player's own calf leans over it, and a flight is read against the whole bodies
beside it as fitted, and fitted round one it enters, since it can run metres off the tracking the
bodies were first gathered round.

One thing the line does not prove. For the contacts the model can take out, it reads what the
model has already enforced, so it is a test only for the kicks, the headers and the
goalkeeper's ball of the events.

## The route

The gaps are closed with physics and optimisation fitted to this data, and with nothing trained
elsewhere. The competition's rules allow open-source projects that are licensed and disclosed, and
disqualify additional data; they do not name weights trained on other data, and none enter this
entry. The gaps that show most are physics and timing, where a learned model adds nothing. The
bodies with no pose take their motion from the measured bodies themselves, 3,057,780 of them in runs
over the two pose matches (`research/checks/render3d_strides.py`).

Two pieces were measured and left out. A motion prior for the trunk and the arms, learned from
this data's own bodies, has nothing to correct towards. Over the clip's 3,396 measured bodies
the drawn arm opens from the trunk a median 0.1 degrees more than the pose the fit sees, 29.1
against 28.9, the two correlated at 0.98, so the arms held out are the provider's keypoints. The
shoulder line is turned from the hip line a median 10.5 degrees as drawn against 10.5 in that
pose, and 13.7 against 13.7 at 4 m/s or more, body by body a median 0.1 less and 0.2 more
(`research/checks/render3d_arms.txt`). A cap on the trunk's angles taken together holds it at
10.0 against 13.7 at a run, which moves many of them a little at once, so the cap acts on the
turn in space of the pelvis, the chest and the clavicles ("The goal", below).

Cloth that drapes does not come from the kit as it is built, the skin's own surface stood off
the body, and it is the second piece left out. Simulated on that mesh, each point of the shirt
and the shorts on a leash to its place on the skin and tethered to the cloth's fixed edge, it
takes 30 to 37 ms a pose frame for the 22 bodies and stretches less, 3.3% of its free edges over
a tenth longer than at rest against 10.2% as skinned, but the seat of the shorts follows the body
more in a crouch, 2.68 cm under its own convex hull against 2.18 over the clip's 170 lowest
bodies, 1.80% of its points lie inside the body against 0.60%, and the shorts come out creased.
Laid over its hull at rest, with nothing simulated, the seat moves a median 0.36 cm and reads
2.37 cm in the same crouch. Through the page's channel, a basis and int8 codes over the rest
mesh shaded by its normals at rest, the simulated cloth would also lose a median 4.2 mm of
offsets of 20 mm at 64 components (`research/checks/render3d_cloth.py`, read in
`research/checks/render3d_cloth.txt`). A cloth that drapes asks for a garment cut of its own
over a body drawn under it, its points and normals sent per frame, and contact with the whole
body.

- **The ball**, built (`trackviz.ball`): one flight per stretch between two contacts, with
  gravity, drag, spin, a bounce that takes speed off and a slide and a roll, fitted to the
  tracking; a header may send it down. The method is Grad et al.'s (CVPR 2026 Workshops), the air
  Goff & Carré's (2012) and the pitch's ranges FIFA's; the sliding friction has no open source and
  is fitted in a wide range. The page draws it from that flight, so a bounce lands on the turf at
  any frame rate.
- **The touches**, built: a kick on the frame and the boot that swings fastest the way the ball
  leaves, the ball against that boot, and a shorter smoothing of the legs round it. The boot is
  not brought to the ball: at a kick the two stand up to a metre apart in the data, and the ball
  goes to the boot. A header sits on the head, a ball in the air on the body at its height, a
  goalkeeper's in his hands, and a change of the tracking's ball that no event lists on the body
  nearest it ("The ball off the body").
- **The boots**, built (`trackviz.avatar`): each one its foot's own surface, 6 mm off the skin
  with a sole of 12 mm, its collar level 1 cm over the ankle with a lip under the sock, in one
  colour. A boot stands and is planted on its convex hull's points.
- **Flight**, built for a run (`Avatar.flight`): up to six pose frames with no boot in stance, the
  body on the arc gravity gives a flight that long. It is found before the feet are planted, not
  inside that optimisation. **Jumps** are not: the clip holds none, its one ball in the air being
  met crouching, so the same rule is left at the length a run's flight has and a jump from
  standing would not be found.
- **The goal**, built: the bodies round the ball are obstacles to its flight, and the fit pulls
  back a turn in space of the pelvis, the chest or a clavicle past 400 degrees a second from one
  frame to the next, so a pose as noisy as a keeper going to ground does not throw the body
  about. With the clavicles left free the shoulders swing on them past a trunk at its cap, 1,004
  degrees a second in the first window of the whole match against 489 with them held, and the
  pose itself jumps there, a shoulder line at 3,537 degrees a second on a body it gives as
  resolved. A body gone to ground rests on its lowest point, a knee or a hip, and no vertex lies
  more than 2 cm under the turf. Its height still jumps where the fitted posture changes in one
  frame.
- **The legs**, built (`trackviz.avatar`): the joints cross a body's legs now and then, and the rows
  where they do are fitted once more with spheres along each thigh, shin and foot held out of the
  other leg's, the proxy of Bogo et al. 2016 read off this body's own skin, every other row and
  every player's proportions left as they were; the planting holds the same spheres apart. Held from
  the start of the fit, the spheres move every player's proportions and with them 3,024 of the
  clip's 4,202 bodies by over a centimetre, so they come after it.
- **The bodies with no pose**, built (`trackviz.strides`): the joints of the measured body of the
  two pose matches that moved as the tracking moves each one, matched frame by frame on where its
  point was and will be within 0.4 s and followed along its own run, drawn as estimated. Every such
  body is lent a stride, the slow ones too. Covered and dressed again, a measured body lies nearer
  its own joints than a standing one only when it runs (`research/checks/render3d_strides.txt`), and
  a lent body is fitted, lifted and planted after the measured ones, over its own player's rows, so
  a measured body is drawn the same with it or without it.

## One pipeline, two speeds

Two builds, one on a GPU, the better and the faster, and one on a CPU as close to it as it can be,
for a machine with no GPU. One code path serves both, since two would drift apart.

- **Building the clip.** One code path fits and plants the bodies on a GPU or on a CPU, asked for
  with `--device`, and the two build the same passage with bodies of their own. Built on the CPU
  and read once by `check_realism.py`, the clip passes the lines the GPU's passes but one, J.
  Lolley's kick, whose boot moves the ball's way at 9.0 m/s where the ball asks 9.2 and the GPU's
  boot reaches 9.6, with figures a little apart: 8 touches for 7, 7 flights for 6, 2 bounces for 3
  and 6 contacts for 5, the ball's velocity changing by 1.5 m/s at the least for 5.2. Body by body
  it is not the GPU's clip. On another CPU build, the one the sheet compares, the vertices lie a
  median 1.2 mm from the GPU's, 45 mm at the 99th percentile and 417 mm at most, where the sheet
  asked the 1.60 and 14.8 mm that the page's own rounding moves a vertex
  (`research/checks/render3d_devices.prereg.md`, read in `research/checks/render3d_devices.txt`).
  Its carry has one touch more, a dribble at pose frame 69, where the ball as drawn lies up to 64
  cm from the GPU's, and Law 11 reads the same
  on every frame, the line within 8 mm and a player's margin to it up to 8.0 cm apart; the clip
  holds no attacker in an offside position, so it does not say whether a tight one would read the
  same. The gap is the CPU's own: built twice on the CPU, the clip differs from itself as much, 60
  mm at the 99th percentile with that dribble on another pose frame, while the GPU built twice gives
  the same bodies, touches, ball and offside to the bit, and the same page and data to the byte. So
  the GPU's build is the reference, the one published and the one every figure here is read on,
  and a CPU's is for a machine with no card, as close as it can be, the gap above measured and said.
  With the machine free the CPU builds the clip in 697 s. The other times the saved comparison
  prints are no timing: the GPU's 135 and 140 s ran with the card's clock unread, and the second
  CPU build's 997 s beside another job. pymomentum's CPU build does not load MHR, a segmentation
  fault in mhr's own loader, so the processor runs the package's own build of it, tried with the
  card hidden and not on a machine with none
  (`architecture.md`, "Without a GPU"; `research/checks/render3d_devices.deviation-2026-12-01.md`).
- **Watching it.** The page draws one scene, one motion and one camera at two levels of picture: a
  high one for a dedicated card and a light one for an integrated card, the same picture with
  fewer effects, a shadow map of half the size, two samples of antialiasing for four, one pixel
  to a point of the screen at most and no film grain. The motion is identical in both, since it
  travels in the data. The page picks the level from its own frame times: it starts high and,
  when frames run slow, lowers its resolution first and then its level; the panel or `?level=` in
  the address holds one. Whether the light level plays smoothly on an integrated card is unread
  ("The picture, as checks").
- **With no graphics card at all** the page takes seconds a frame
  (`prototypes/viewer3d/check_page.py`), so that case gets a rendered video of the clip
  (`prototypes/viewer3d/render_video.py`).
- **The advert.** An offline ray-traced render of the same scene, the same engine on a GPU or on a
  CPU, at the time each takes. Unmeasured.

## Decisions taken

There are three. A touch of the events puts the ball on the boot wherever the tracking has it, with
no bound on that distance, 2.63 m at one touch of the second window: a bound would leave such a
touch with the ball short of the boot, or without the touch. A touch that only the tracking's ball
and the bodies give, inside a carry or not, has the bound of "The ball off the body", since without
one a player was drawn dribbling a pass that rolled 4.75 m from him. The striking boot that moves
too slowly stays a declared failure: one kick of the clip's three has its boot at 9.2 m/s where the
ball asks 10.4, and over two windows of the match the pose's own joints reach what the ball asks at
5 kicks of 27 with no smoothing at all, which shows its single-frame spikes on the leg ("The bar, as
checks").

The third is that a body on the ground is drawn as the fit gives it. There the fitted posture
can change in one frame: the goalkeeper's pelvis drops 32 cm in one at the goal, and on the
clip's bodies with the hips under 55 cm the drawn knees and ankles sit a mean 12.0 cm from the
joints the fit sees, against 2.2 cm on the rest, both read without the legs' spheres and with
the trunk's cap on its angles, and not again. No piece of the fit moves that, the weight the
provider's uncertainty gives the legs, the distance past which a joint counts as an outlier,
the trunk's cap, the hold to the frames either side, the smoothing, the pull to rest or three
times the iterations, since the joints there keep no bone at its length: his thighs measure 32%
to 77% of their standing length on pose frames 173 to 179, his shins up to 154% and his trunk
69%, and over the clip's 68 bodies with the hips under 55 cm half the thighs and shins are over
a fifth off theirs, against one in a hundred standing (`research/checks/render3d_bones.py`). A
skeleton of fixed bones cannot follow such joints, so the legs they give are no target either.
A cap on the limbs' turn spread the drop and opened two larger ones, so it is left out. It is no
accident of this goal: over windows round the match's 27 other shots, 44 stretches of a body
with its hips under 55 cm have a knee or an ankle over 20 cm from the provider's joint, the
goalkeeper's six of the fourteen longest (`research/checks/render3d_legs.py`).

## Running it

A build, a capture with a window and a timing run only with the machine free, one at a time and
under a memory cap.
