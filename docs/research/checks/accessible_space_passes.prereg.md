# Preregistration: accessible-space's pass completion refitted on these matches

Fixed before the search runs. Its sha256 goes to the decision register, and
`accessible_space_passes.py` prints it whenever it runs.

**Question.** Do accessible-space's expected pass completion (xC) parameters, refitted on these
matches by the library's own search, forecast whether the passing team keeps the ball better, out
of match, than its published parameters?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under "medida 1",
written before the search runs. The agent's came after a cost run printed by mistake the published
parameters' Brier on 1996435, 0.1062 against that match's base-rate 0.1109; seen before this sheet
existed, and declared here. A trial run of 500 candidates, whose log loss turned to NaN wherever a
forecast was exactly 1 (float32 rounded the clip's 1 - 1e-15 to 1), printed that the published
parameters chose every fold among the 278 candidates it kept; that bug is fixed, the trial's
results are deleted, and what it printed is declared here too.

**Population and exclusions.** Every pass of the pitch-control protocol
(`pitch_control_passes.py`) in every match under `data/matches/`: a player possession ending in a
pass, successful or unsuccessful, whose next player possession starts in the same period, not from
a restart, at most 10 s later. Left out, each count reported by the script: high passes
(`high_pass`, the ball above 1.8 m; the model simulates ground passes, and the library's validation
removes crosses for that reason), passes without a targeted team-mate, and passes whose passer or
targeted team-mate has no tracked position at the pass frame. The label is whether the passing team
got the ball. At fixing time `--figure` counts 16,072 passes in 20 matches and keeps 14,388, of
which the passing team kept 12,454 (0.866); the balance asks for 10,520 synthetic passes.

**The pass.** From the ball's tracked position at the passer's last frame towards the targeted
team-mate's tracked position there, the direction the passing-options layer draws, never towards
where the ball ended, which on a lost pass is where it was cut out. Its xC is the attacking team's
cumulative possibility along that direction up to the pitch's line, over the library's fixed grid
of pass speeds; velocities are the causal ones, the centred where those are missing.

**The search.** `accessible_space/apps/validation.py` of accessible-space 2.1.1, run on these
matches without its download. Synthetic impossible passes balance each match's classes, drawn as
its `add_synthetic_passes` draws them and kept by its `check_synthetic_pass` as coded (10 m/s, an
opponent under 4 m/s, at least 15 m and 0.5 s, no other attacker reaching the end at 10 m/s or
starting within 7.5 m); they belong to their match's fold. Candidates are drawn uniformly from its
`PARAMETER_BOUNDS`, with `use_fixed_v0` and `exclude_passer` held at True since an option drawn at
a frame has no speed, and the published parameters are candidate 0. N = 25,000 candidates, the
library's own number. The objective is the log loss over real and synthetic passes, the paper's,
with each forecast clipped to [1e-15, 1 - 1e-15] in float64. A candidate whose xC is not a number
on some pass is left out of every fold: on such a pass the library's own
`get_expected_pass_completion` raises an IndexError, as candidate 17 does on 1874553 (`normalize`
with the exact sigmoid, whose exponential overflows).

**Split.** Leave one match out. The folds choose among the same candidates, each by the log loss
summed over the other matches alone, and the chosen candidate forecasts the held-out match's real
passes. The parameters that ship are the candidate with the lowest log loss over every match.

**Main metric and how it is read.** The Brier score of the pooled out-of-fold forecasts on the real
passes, against the published parameters' on the same passes: their paired difference, with its
95% interval from 1,000 bootstrap resamples of matches. The refit improves on the published
parameters when that interval lies below 0. Brier skill against the out-of-fold base rate, AUC and
ECE (ten equal-count bins) are reported and decide nothing.

**Controls.** The out-of-fold base rate; the pass length alone, a logistic regression out of match;
a shuffled-label search over the first 1,000 candidates, labels permuted within each match, chosen
and scored on the shuffled labels, read by its BSS's 95% interval from the same 1,000 bootstrap
resamples of matches: an interval wholly above 0 is a leak, one that reaches 0 or below is chance,
since a single shuffled value can land above 0 by chance, as the DAS xG measure's did on 12 Nov
(`das_xg.deviation-2026-11-12.md`); and, as a reference and never a label, the provider's xPass of
the targeted option on the same passes (`../../to-do.md`, process rule 17).

**No leak.** Each fold's choice subtracts the held-out match's sums from the totals it minimises,
and synthetic passes sit in their own match's fold.

**Stopping.** One search of N candidates and one report, untouched after the result is seen. A
fault found afterwards is written in a dated file beside this sheet before any rerun, and both
results are given.

**Failure.** The paired difference's interval contains 0 or lies above it: the refit does not beat
the published parameters on these matches. The refit ships all the same, since it reads no data but
these matches', and its card says so. If neither forecast beats the base rate, the legend does not
call xC a probability, as with pitch control.
