# Deviation, 12 Nov 2026: the shuffled-label control of the DAS xG measure

Written beside `das_xg.prereg.md` after its one pass and before anything else is run, as the sheet
asks of a fault found afterwards.

## What the pass printed

`python docs/research/checks/das_xg.py --score`, sheet sha256
`df1136ad445d76a8a5a7cc5bdfd69895e5db2efa0248a87dc8073ee881715600`, 3.41 s: 417 shots, 49 goals,
20 matches, 1,000 resamples of matches.

| candidate | Brier | BSS [95%] | AUC [95%] | ECE | Brier - library_refit [95%] |
|---|---:|---:|---:|---:|---:|
| library | 0.0925 | +0.117 [+0.064, +0.165] | 0.772 [0.702, 0.831] | 0.0424 | +0.0005 [-0.0079, +0.0086] |
| library_refit | 0.0920 | +0.121 [+0.000, +0.208] | 0.757 [0.686, 0.816] | 0.0133 | +0.0000 [+0.0000, +0.0000] |
| surface | 0.0919 | +0.122 [+0.002, +0.208] | 0.759 [0.690, 0.814] | 0.0183 | -0.0001 [-0.0006, +0.0005] |
| distance | 0.0914 | +0.127 [+0.035, +0.190] | 0.761 [0.694, 0.817] | 0.0339 | -0.0006 [-0.0046, +0.0029] |
| base rate | 0.1047 | +0.000 [+0.000, +0.000] | 0.252 [0.188, 0.332] | 0.0878 | +0.0127 [+0.0000, +0.0256] |

Shuffled labels, `library_refit` fitted on permuted goals and scored against the true ones: BSS
+0.035. The sheet reads a value above 0 as a code fault and stops the measure there, so the table
above decides nothing yet.

## Why it may not be a fault

One permutation fits slopes that are noise. Scored against the true goals, those slopes help when
they happen to point the way the true ones do and hurt when they do not, so one draw can land
above 0 without any fault; the sheet's rule cannot tell the two apart from a single draw.

## What is run next, and only this

The control's own distribution: the same fit and score for permutations 1 to 200 of the goals,
each with its own seed, the candidates untouched. A fault would show as a distribution centred
above 0; chance, as one at or below 0 with the observed +0.035 inside it. Its result is added
below, and how the measure is read from here is Jaime's call.

## The control's distribution

Run with the measure's own functions, 8.23 s. The original permutation gives BSS +0.0351 again.
The 200 others: mean -0.0032, median -0.0040, 95% of them between -0.0733 and +0.0653; 93 of 200
above 0, and 29 at or above +0.0351. The control sits where chance puts it, and the sheet's rule,
one draw at or below 0, fails by chance close to half the time.

## The rerun, written before it runs

Jaime had no criterion on how to read it ("no tengo criterio sobre esto"), so the agent took the
reading the repo's rule asks of an analysis changed after its data was seen: this correction, then
one more pass, and both results given (decision register, 12 Nov). The control becomes the mean BSS
of `library_refit` fitted on permutations 1 to 200 of the goals, each with its own seed, and scored
against the true ones: at or below 0 it passes, above 0 it is a code fault and the measure stops.
The script prints the first pass's single permutation too. Candidates, population, label, folds,
metrics, intervals and the decision rule are untouched, so the table cannot change.

## The second pass

19.65 s. The table is the first pass's, line for line. The first pass's one permutation gives
+0.035 again; the control as rewritten passes, a mean of -0.0032 over 200 permutations, 93 of them
above 0 and 95% of them in [-0.0733, +0.0653].

By the sheet's rule no candidate replaces `library_refit`: no paired difference's interval lies
below 0 (`library` [-0.0079, +0.0086], `surface` [-0.0006, +0.0005], `distance`
[-0.0046, +0.0029]). `library_refit` ships, the package's `trackviz.xg` as it stands, and its BSS
interval clears 0 by a hair: +0.121 [+0.0002, +0.2077] at four decimals, the same resamples as the
`tabpfn_xg.py --card` run that printed them.
