# Preregistration: the xG of the DAS value field

Fixed before the measure runs. Its sha256 goes to the decision register, and `das_xg.py` prints
it before it scores.

**Question.** Which xG of the shot's location alone forecasts goals best, out of match, on the
open-play shots taken with the foot, to serve as the value field V(x) of dangerous accessible
space?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under "medida 2",
written before the measure runs.

**Candidates.** Four, so the winner is the best of four:

- `library`: accessible-space 2.1.1's prefit logistic regression on the distance to the goal mouth
  and its opening angle, as the package computes them, the angle with the goal at 52.5 m;
- `library_refit`: the same two features with each match's goal line, refitted;
- `surface`: distance and visible angle to the goal's centre (Robberechts & Davis 2020, Eq. 1), an
  unpenalised logistic regression, the location surface of Jaime's earlier xG work;
- `distance`: distance alone, standardised, with an L2 penalty at C = 1.

V(x) is evaluated at spots nobody shot from, so the models that read the shot's context (a set
piece, a header, the pressure, the keeper) stay out. TabPFN enters only with its licence read at
the source and the organisers' written OK; if it does, the addition is written in a dated file
beside this sheet before it runs, and both results are given.

**Population and exclusions.** Every player possession that ends in a shot, in every match under
`data/matches/`. Left out, each count reported by the script: shots whose possession started from
a corner or a free kick, shots whose assist (the same team's pass just before, in the same period)
started from one, headers, and shots without a location. V(x) values the reception of a ground
pass or a carry in open play, which ends in a shot with the foot; Martens et al. 2026 remove set
pieces too. At fixing time the script keeps 417 shots with 49 goals.

**Label.** A goal of the shooter's team right after the shot, `game_interruption_after ==
"goal_for"` on the shot's own row. The one shot followed by `goal_against` counts as no goal for
the shooter (`../../to-do.md`, process rule 23).

**Split.** Leave one match out: each match's shots are forecast by a fit on the other matches'
kept shots, and the base rate is the training matches' scoring rate.

**Main metric and how it is read.** The Brier score of the pooled out-of-fold forecasts, with its
skill (BSS) against the out-of-fold base rate; 95% intervals from 1,000 bootstrap resamples of
matches with the forecasts fixed, and each candidate's paired Brier difference against
`library_refit` on the same resamples. AUC and ECE (ten equal-count bins) are reported and choose
nothing.

**Decision rule.** `library_refit`, the library's own value model with each pitch's goal, is the
incumbent. Another candidate replaces it only when its BSS interval lies above 0 and its paired
Brier difference against `library_refit` lies below 0; of several, the one with the lowest Brier.
Otherwise `library_refit` ships, and its card says whether its BSS interval clears 0.

**Controls.** The base rate, at BSS 0 by construction. Shuffled labels: `library_refit` fitted on
permuted goals and scored against the real ones has to sit at or below BSS 0; above it is a code
fault, and the measure stops there. The best single feature is the `distance` candidate.

**Stopping.** One pass with everything above, untouched after the result is seen. A fault found
afterwards is written in a dated file beside this sheet before any rerun, and both results are
given.

**Failure.** No candidate's BSS interval clears 0: location alone does not forecast these shots
better than their base rate, and the card says so.
