# Preregistration: the smoothing of the velocity that is drawn

Fixed before any smoother runs on the data. Its sha256 goes to the decision register, and
`smoothing.py` prints it whenever it runs.

**Question.** `trackviz.kinematics` draws each player's velocity from a centred Savitzky-Golay
filter of 11 frames and order 2. On these matches, does another smoother of the positions give a
velocity closer to how the player moved, by a margin that shows in an arrow?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under "brief 7:
qué suavizado", written before the look below.

**Seen before fixing.** `smoothing.py --look` reads the positions and runs no smoother. At fixing
time it printed, over the 19,334,986 player rows of the 20 matches, that the provider's positions
arrive low-passed. 99.3% of the power of the step between two frames lies under 0.5 Hz and 99.9%
under 1 Hz, with its lowest point at 1.17 Hz, and from 3 Hz up it is 1.11 times what rounding to
the centimetre gives alone. The second differences of the positions correlate at +0.41, +0.60,
+0.50, +0.44 and +0.37 over lags of one to five frames, the mean over the matches, and at +0.35
or more in each of them, where white noise gives -0.67, +0.17 and 0. A frame set apart is
therefore predicted from its neighbours to the centimetre whatever the method, and its error
would only say which smoother smooths least, so no measure here sets frames apart.

**The reference.** The body pose is a product of its own, generated apart from the tracking
(`../../data_specs/data_contract.md`, gotcha 16), at 25 fps, in two matches. Its mid-hip is a
second measurement of where the same player is. In the look it follows the tracked point up to
about 0.7 Hz (coherence 0.98 and 0.99 at 0.16 Hz, 0.95 and 0.98 at 0.31 Hz, 0.38 and 0.53 at
0.62 Hz, on 304,998 and 313,024 common frames, a median 0.22 and 0.20 m apart) and keeps a floor
of its own above it, 9 to 87 times the power of the tracking's step at 1, 2, 3 and 5 Hz. The
reference velocity at an even tracking frame f, whose pose frame is 2.5 f, is the mid-hip's
displacement between the pose frames 2.5 f - 2 and 2.5 f + 2, over 0.16 s, where the pose resolves
the mid-hip on those two and on 2.5 f. A reference speed above `kinematics.MAX_SPEED_MS` is left
out as the tracking's own broken steps are, and counted.

**What the reference assumes.** That the pose's error is independent of the tracking's. Then the
mean squared difference between a candidate and the reference is the candidate's own error plus a
constant, and the candidates rank as they would against the truth. It cannot be shown here: both
products come from the same broadcast. If they shared an error, the measure would favour whoever
smooths least, so a win of the least smoothed candidate is read beside the known tracks below.

**Population and exclusions.** Every even tracking frame of a player in the two pose matches that
sits in a run of 51 frames or more, as `kinematics` cuts its runs, and has a reference. The
reference exists where the pose resolves the player's mid-hip, and what is measured there is taken
for the whole tracking (`data_contract.md`, gotcha 4). Counts per match are printed.

**Candidates.** Each smooths x and y apart inside a run and returns a velocity at every frame of
it. A frame where any of them draws a speed above `kinematics.MAX_SPEED_MS` is left out for all of
them, and a configuration that returns no number on some frame of the population is left out of
both folds, named.

| family | call | configurations |
|---|---|---|
| Savitzky-Golay | `scipy.signal.savgol_filter`, `deriv=1`, `mode="interp"` | windows of 5, 7, 9, 11, 15 and 21 frames, orders 2 and 4 |
| Butterworth | `scipy.signal.butter` and `sosfiltfilt`, then `np.gradient` | orders 2 and 4, cutoffs of 0.5, 0.75, 1, 1.5, 2 and 3 Hz |
| Kalman with an RTS smoother | `pynumdiff.kalman_smooth.rtsdiff`, forwards and backwards | orders 1, 2 and 3, and its own twelve seeds of the noise ratio's log, -9 to 9 in steps of 2, 12 and 16 |
| smoothing spline | `scipy.interpolate.make_smoothing_spline`, its derivative | `lam` by its generalised cross-validation, and at 1e-5, 1e-4, 1e-3, 1e-2, 1e-1 and 1 |
| Whittaker-Henderson | `scipy.signal.whittaker_henderson`, then `np.gradient` | orders 2 and 3, `lamb` by its REML, and at 0.1, 1, 10, 100 and 1000 |

Seventy-nine configurations, the present filter among them, the Savitzky-Golay of 11 frames and
order 2. scipy 1.18.1 and pynumdiff 0.3.

**Split.** Each family's configuration is chosen on one pose match, the one with the lowest mean
squared difference to the reference there, and scored on the other, both ways round. What ships,
if anything does, is the configuration with the lowest over both.

**Main metric and how it is read.** For each family, d, the mean squared difference to the
reference of its chosen configuration minus the present filter's, on the frames of the scoring
match, pooled over the two folds, in m²/s². The reference's own noise cancels in d. Its 95%
interval comes from 1,000 bootstrap resamples of players, a player in a match being the unit. A
family improves on the present filter when that interval lies below 0. It replaces it in
`trackviz.kinematics` when three more things hold.

- On the hard accelerations its interval does not lie above 0. They are the tenth of the
  population with the largest second difference of the delivered positions over half a second
  each side, read off the tracking and off no candidate.
- On the known stop below it draws no more speed half a second after the halt than the present
  filter does, to the 0.05 m/s the constant track allows. The present filter's window ends at the
  halt and draws none, where a filter with no end to its window keeps a tail of millimetres a
  second.
- Across every match, the arrow it draws differs from the present one's by more than the arrow's
  own stroke on at least one player-frame in 22, one arrow a frame. The arrow spans 1.0 s of
  travel and its shaft is 0.30 m wide (`viz.paths.ARROW_S`, `ARROW_M`), so the margin is 0.30 m/s.

Among the families that pass, the lowest d is taken, and a Savitzky-Golay of another window in its
place when the interval of their paired difference contains 0, since that changes one constant and
adds no dependency. Root mean squared differences, the share of arrows that change and each
configuration's score on both matches are reported and decide nothing else.

**Controls.** The central difference of the delivered positions (`np.gradient`), the floor of no
smoothing. A velocity of zero, whose mean squared difference is the reference's own size. The
present filter and the central difference read one and two frames early and late: each must score
best unshifted, or the two clocks are not aligned and the reference cannot judge a filter with no
lag. The reference taken over one and over five pose frames each side, reported, deciding nothing.

**Known tracks first.** Before the data, every configuration runs on four tracks of known
velocity, sampled at 10 fps and rounded to the centimetre: a constant 5 m/s; a start from rest at
3 m/s² up to 7 m/s; a stop from 6 m/s at -4 m/s², then two seconds still; and a cut, 4 m/s whose
direction turns 90 degrees over half a second. The accelerations are set here as hard efforts. A
configuration more than 0.05 m/s off the constant track, ten frames or more from its ends, cannot
draw a steady run: a fault in its call is fixed, and one that is the library's own is left out of
the data, named. At fixing time `smoothing.py --known` leaves out eleven of the Kalman smoother's
thirty-six, the ones with the lowest noise ratios (-5 and under at order 1, -3 and under at orders
2 and 3): `rtsdiff` starts every run from a velocity of zero under a fixed prior, which a low
ratio never lets the positions correct. Its Butterworth filters run over 50 frames of padding,
since scipy's default left the two at 0.5 Hz off that track. These tracks carry no filter of the
provider's and tune nothing.

**No leak.** A fold's choice reads the scores of its choosing match alone. `smoothing.py --report`
prints, per fold and family, the match that chose and the match that scored, and fails if they are
the same.

**One Euro on the head, exploratory.** The head's angle has no second measurement, so this part
decides nothing and `orientation.smooth_angles` stays as it is. One Euro (Casiez, Roussel & Vogel
2012; the authors' `OneEuroFilter` 0.2.1), a causal filter, is set beside the centred
Savitzky-Golay of 7 frames and order 2 on a head turn of known shape with noise the size of the
pose's stated error, by its error and its lag, and on the measured head angles by its lag against
the centred filter and its total variation. It is cited as exploratory wherever it is cited.

**Stopping.** One pass of the configurations the known tracks keep and one report, untouched after
the result is seen. A fault found afterwards is written in a dated file beside this sheet before
any rerun, and both results are given.

**Failure.** No family's interval lies below 0: the pose does not separate the smoothers from the
present filter, which stays, and its docstring says so. A family improves on average and fails on
the hard accelerations or the stop: it is not taken, and the report says where it loses. A shifted
control scores better than the unshifted one: the reference cannot judge, and nothing is read off
it.
