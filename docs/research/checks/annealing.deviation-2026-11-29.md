# The annealing's measure, deviation of 29 November 2026

Written after the second pass of `annealing.py` was read and before a third stage is run. The
measure stays exploratory, with no sheet, and its rule of reading does not change.

## What was seen

`trackviz.annealing.Annealing` changes two things in how databallpy's search accepts a move. It
judges a move against the frame it stands on, where databallpy compares with the best found, and
it starts its temperature on the scale of the objective's own losses, where databallpy starts at
100 / ln 2 whatever the objective. One toy case had been taken to pin both, a defender 5 m from a
spot, where databallpy's class stalls. Run with one change reverted at a time, that case is solved
on ten seeds of ten with either reverted alone and on three of ten with both reverted. So the
stall needs both of databallpy's choices, and the case shows neither change to be needed by
itself.

A second reading was wrong in its words. The sample's second half did not rank the variants, but
frame 8266, one of the two that led to the scattered start, belongs to it, so for the second
pass that half is not a clean hold-out.

## What the third stage adds

On the 20 frames the variants were tuned on, with the same three seeds and the same budget of
500 proposals, three more searches, each the default (a step of 1 m, cooling of 0.9, 100
scattered proposals) run through a copy of `Annealing.run` kept in the check:

- the copy with nothing reverted, a control whose every run has to give the default's own score;
- the copy accepting a move against the best found, as databallpy does;
- the copy starting at databallpy's temperature from the first step, with no probes.

Each is read as the default is, by its mean share of the best gain any tuned variant found on
the same frame and seed, and by its difference from the default run by run.

## What it can change

The agent's prediction is in the decision register, written before the run. It expects
databallpy's acceptance within 0.02 of the default's share and its temperature further off.
Whatever comes out, no code is taken out of the package on it, so both changes stay and the
documents say what was measured of each. The second half of the sample is not run.
