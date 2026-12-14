# The figures in words: model card

The card of the demo in `words.py`, which puts the pitch control of a passing moment into a short
paragraph in football words for a coach, by wordalisation (Caut et al. 2025), outside the package.

**The statistical model.** At the passing moment the package's pitch control layer gives the team
on the ball its control of every metre of the pitch, databallpy's model read the right way round.
On the passes of every match it ranks who got the ball well, and it is no probability of winning
it (`trackviz.pitch_control`). Three shares are read off it, each the team on the ball's mean
control over one zone. They are the space within five metres of the passer, the same round the
player the pass was aimed at, and the opponent's final third. Five metres is the radius the
provider uses when it counts opponents near a targeted player. These three were chosen over the
penalty area and the pitch ahead of the ball once their distributions had been drawn (`figure`,
`look`). The penalty area and the pitch ahead moved almost together, and a moment's z-score moved
furthest on those two within two frames of its pass (`look.txt`).

**The normative model.** Each share is a z-score against every pass that fed a shot in the
matches present, the moment itself left out. Against every pass, a pass before a shot reads below
average on the passer's and the receiver's space more often than not, so the reference is the
moments of the same kind, as Caut et al. read a player against his own position. The z-score
becomes one of Caut et al.'s six words, from 1.5 outstanding, from 1.0 excellent, from 0.5 good,
from -0.5 average, from -1.0 below average and poor under it, and the synthetic text gives no
number but the minute. Every word is relative. An outstanding share is more than such passes
usually have, which does not mean the team owns that space.

**The prompt**, in Caut et al.'s four steps. Who it is is the system prompt, a football analyst
writing for coaches and scouts. What it knows comes as question and answer pairs on what pitch
control is and is not, what each zone says, what the six words mean on one scale and what the
description cannot tell, the shot's outcome among it. What data to use is the synthetic text. How
to answer asks for three sentences and eighty words at most, no number but the minute, no
probability, nothing after the pass, and gives three examples written by hand on made-up teams and
players. Each call runs `claude -p` in safe mode, with no tools and no session kept, so the model
sees the prompt and the block of environment Claude Code adds, the model's name and the date, and
none of Claude Code's instruction files, memory, skills or hooks. A probe call reported nothing
else in its context.

**The check.** A second call reads the class of each share back from the paragraph alone, given
the same scale of words, Caut et al.'s reconstruction. A paragraph written from the same prompt
with no data is the control, and a class drawn at random, each as likely, is the floor. The
paragraphs are also read by hand, claim by claim, against their synthetic text.

**Evaluation.** Exploratory, on twelve passes of one match, three paragraphs each, written by Opus
5.5 and read back by Sonnet 5.5. Read back with the scale of words it was written with, the judge
recovers every band, which shows the writer keeps the vocabulary, not that a coach reads it the
same. Without the scale it recovers 98 of 108, every miss one band too low above average and none
the wrong way. Written with no data, the paragraph invents nothing. By hand, no paragraph claims
what its description does not hold, and one is doubtful (`report.txt`, `reading.md`).

**Limitations.** A share describes one instant, and its word can move one band within two frames
of the pass. The shot's outcome is left out of the description, so no paragraph can lean on it.
The moments come from one match. The writer is a general model told what the numbers mean, with no
training on this data, and its paragraphs are read by hand before any of them is used.
