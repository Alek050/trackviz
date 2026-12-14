# Preregistration: who marks whom, Franks et al.'s model fitted on these matches

Fixed before the fit runs. Its sha256 goes to the decision register, and `marking.py` prints it
whenever it runs.

**Question.** In the organised defence of these matches, does a defender's position follow the
attacker that Franks, Miller, Bornn & Goldsberry's (2015) who's-guarding-whom model assigns him, out
of match, better than it follows the same attackers 30 s later, when no marking can be read?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under "marcaje",
written before the fit runs.

**Population and exclusions.** Every tracked frame of every match under `data/matches/` inside a
phase of play whose `team_out_of_possession_phase_type` is `low_block`, `medium_block` or
`high_block`, with that phase's team out of possession marking: the provider's organised defence,
the football counterpart of the half-court possessions the paper fits on. Each phase is cut into
stretches of consecutive tracked frames with one line-up (`trackviz.marking.stretches`). Goalkeepers
are left out of both teams. A stretch whose defenders or attackers are not ten, a sent-off player's
team, is left out. The script reports every count.

**The model.** `trackviz.marking`: a defender marking attacker k stands about gamma_o O_k +
gamma_b B + gamma_g G, the attacker, the ball and the centre of the goal line he defends, with the
weights summing to 1, normal with sigma metres each way; whom he marks stays from one frame to the
next with probability rho and moves to each other attacker with (1 - rho) / 9; each defender's
chain is independent, all attackers equally likely at a stretch's first frame. Fitted by the
paper's EM: the E-step by `trackviz.marking.forward_backward`, the M-step as section 2.1 writes it,
the weights by weighted least squares under their sum, sigma from the weighted residuals and rho
from the expected stays.

**Fitting.** Three starts, (gamma, sigma, rho) = ((1/3, 1/3, 1/3), 5 m, 0.9), ((0.62, 0.11, 0.27),
2 m, 0.99), the paper's basketball values, and ((0.9, 0.05, 0.05), 10 m, 0.5). EM stops when no
weight moves by more than 1e-6 and rho by more than 1e-7 in an iteration, or after 1,000
iterations. The fit that ships is the start with the highest log-likelihood on every match.

**Split.** Leave one match out: the weights, sigma and rho are fitted on the other matches, from the
first start, and score the held-out match. The unit is the match.

**Main metric and how it is read.** The held-out log-likelihood per defender and frame, the
model's against the control's on the same frames, their difference per match, and its 95% interval
from 1,000 bootstrap resamples of matches. The model reads marking when that interval lies above 0
and its fitted gamma_o is above the control's.

**Control.** The same model, fitted and scored the same way, with every attacker's position taken
300 frames (30 s) later in the same period; a frame where an attacker is not tracked then is left
out of both, so the two are scored on the same frames. The ball and the goal stay at the frame,
so only the attackers' term loses its meaning.

**Reported, deciding nothing.** Whether the three starts land within 0.01 of each other on every
weight; each match's own fit, its weights' spread against the paper's 0.62 ± 0.02 over 100
basketball games; the in-sample log-likelihood; and a figure of each defender's offset from the
spot of the attacker he most likely marks, the model's against the control's.

**No leak.** Nothing is learnt from a label: the fit reads positions only. Each held-out match is
scored with parameters fitted without it.

**Stopping.** One fit and one report, untouched after the result is seen. A fault found afterwards
is written in a dated file beside this sheet before any rerun, and both results are given.

**Failure.** The interval reaches 0 or lies below it, or gamma_o is not above the control's: the
model does not read marking from these positions, the layer is not drawn as who marks whom, and the
decision goes back to Jaime.
