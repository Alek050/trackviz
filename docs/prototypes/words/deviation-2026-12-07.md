# Deviation, 7 December 2026: the check without the scale

Written before the second batch runs.

The first batch read back 108 classes of 108 from the 36 paragraphs written from data. The writer
and the judge were both given the same scale of words (`SCALE` in `words.py`), which entered the
check after a probe in which a judge with no scale read "far more room" as excellent where the
scale says outstanding. Each paragraph names its band in the scale's fixed phrase, so a judge that
holds the scale only has to recognise the phrase, and the first figure measures that the writer
kept the vocabulary rather than how the band reads to someone who does not know it.

The second batch changes one thing. The same judge, Sonnet 5.5, reads the same 36 paragraphs with
the same prompt less the scale's sentence, and its answers go to `out/check-plain/`. Nothing is
rewritten and the paragraphs written with no data are not read again, since their judge answered
"not stated" for every share. Both results are given, the first as it stands, and neither replaces
the other. One batch, no repeat.
