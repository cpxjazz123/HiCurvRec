# Issue #1067 report - v28 post-hoc L3 calibration, recip pilot

## Stage2

Single-card 1000 epochs; SID `126ab0b4edebf8891f6e2128580e1e680adba3fa7878f39f9365238b369ac4be`;
collision 0.066720.
L1/L2 prefixes bitwise v26; only 264 L3 tokens changed. Export check 0 differing items.

## Stage3

150 epochs, single-card, trace rows 24772, `rank_mismatches=0`.
Full hits **1775**, R@10 **0.0716535**, L3|L2 0.8107.

## Decision

**NEGATIVE.** Full 1,775 < v26 2,072 < Phase 1 2,136. L1/L2 dropped despite
bitwise-identical Stage2 prefixes; L3 collision rose to 0.0667. Stop; no
Stage4/R2/replay/second seed.
