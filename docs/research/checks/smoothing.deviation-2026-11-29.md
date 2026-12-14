# Deviations from the smoothing sheet, 29 November 2026

Written on the day of the measure and after its reruns. The sheet, `smoothing.prereg.md`, asks
for this file before a rerun, so it comes late. The population, the candidates, the split, the
measure, the reading rule and the verdict are as the sheet fixed them, and every pass of the
report below prints the same lines.

## The report ran three times

The sheet asks for one report, untouched after its result is seen. The configurations were
smoothed once (`--run`), and the report read those arrays three times.

- The first pass built its table of squared errors a column at a time, and pandas' warning for
  that went into its output file, repeated.
- The second builds the table in one go and runs with warnings as errors, its standard output
  apart. It is the first pass line for line.
- The third sends the line that names the figure's file to standard error, since the figure is
  kept out of the repository. It is the second pass without that line, and it is
  `smoothing.txt`.

From the sheet's commit to the third pass, `git diff 051821f -- docs/research/checks/smoothing.py`
holds the Kalman smoother's import moved inside its call, that table, the figure's axes and its
line, a return type and three names. No constant, grid, split or rule is among them.

Two modules the check imports were edited while a pass ran, `trackviz/layers.py` under `--run`
and `trackviz/viz/canvas.py` under the second report, each after the pass had loaded it. A
process keeps the module it loaded, and the second report is the first line for line
(`../../to-do.md`, rule 143).

Three of the 138 tasks of `--run` were on disk when it started, written minutes earlier by a
timing pass of the same code after the sheet's commit, and a task already written is skipped:
the spline with generalised cross-validation, a Kalman smoother and the present filter, all on
1996435.

## Where the sheet's words and the check differ

- The sheet has the pose's mid-hip follow the tracked point "up to about 0.7 Hz". No mode prints
  that figure. `--look` prints the coherence of the two at four frequencies, which the sheet
  gives beside it, 0.98 and 0.99 at 0.16 Hz, 0.95 and 0.98 at 0.31 Hz, 0.38 and 0.53 at 0.62 Hz
  and 0.02 and 0.03 at 0.94 Hz (`smoothing_look.txt`), and 0.7 Hz was read by eye between the
  last two.
- The sheet's stop is "then two seconds still". The track stands still for 2.5 s after the halt
  (`tracks`), and the speed after the halt is read half a second into them, as the sheet says.
- "The tenth of the population" that accelerates hardest is a tenth of each match's rows, taken
  match by match. The sheet does not say whether the two matches are pooled.

## What is read again

Nothing. The verdict is the one the sheet's rule gives on `smoothing.txt`: no family's interval
lies below 0, so the pose does not separate the smoothers from the present filter, which stays.
