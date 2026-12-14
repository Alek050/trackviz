# The annealing's measure, deviation of 28 November 2026

Written after the first pass of `annealing.py` and before the second. The measure is exploratory
and has no sheet. Its rule of reading was fixed in the decision register before the first pass and
does not change: the annealing fits an interactive use if at 500 proposals it reaches a median of
80% or more of the drop of a run of 5,000, over 40 frames with a player on the ball of 1996435 and
three seeds each, and it fails if it does not lower the danger more than a random search with the
same budget inside the same limits.

## What the first pass gave

Seven variants were tuned on the first 20 frames, a step of 0.2, 0.5 or 1 m with a cooling
stretched over the budget or databallpy's own 0.9, and a step of 0.5 m that only climbs. The best
was the step of 1 m with the cooling of 0.9, at 0.974 of the best gain any variant found on the
same frame and seed. Read on the 40 frames, it lowered the danger by a median of 38.9% of the
frame's, reached a median of 92.3% of its run of 5,000 at 500 proposals, and ended lower than the
random search on 95% of the frames.

## What was seen in it

- The best step is the largest one tried, so the grid did not hold its optimum.
- On 2 of the 40 frames, 8266 and 12257, the random search ended 0.91 and 0.89 m² lower than the
  annealing, and the run of 5,000 did not catch it either (a drop of 0.99 and 1.87 m² against
  the random search's 1.81 and 2.15). With a cooling of 0.9 the annealing only climbs after some
  forty proposals, one player at a time, and on those frames it stays on a local optimum.

## What changes in the second pass

Four more variants are tuned on the same 20 frames, each with the cooling of 0.9:

- a step of 1.5 m and one of 2 m;
- a step of 1 m after 50 or after 100 scattered proposals, each of which places every player the
  search may move at random inside his limits, the search going on from the best of them.

The variant chosen is again the one with the highest mean share of the best gain on the 20
frames, now among the eleven. If it is another, the 40 frames are read again with it and with its
own run of 5,000, and the report gives both readings, the first pass's variant and the second's.
The frames, the seeds, the budget, the two references and the rule of reading stay as they were.
