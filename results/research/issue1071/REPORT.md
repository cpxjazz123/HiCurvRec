# Issue #1071 report - v30 recip pilot

## Stage2

Single-card 1000 epochs; SID `3edb34c521e129601723114cf3b256bc3660f63fdfc7613488c61c4b81d50f71`;
collision 0.0433380 (v26 0.0458577); L3 max bucket 64 (v26 97); L3 entropy
normalized 0.99716 (v26 0.99610); export check 0 differing.

## Stage3

150 epochs, single-card; trace 24,772 rows, `rank_mismatches=0`.
Full hits **1913**, R@10 **0.0772243**, L3|L2 0.6590.

## Decision

**NEGATIVE.** Below v26 2,072 and Phase 1 2,136, despite better L3 usage and
collision. Stop; no Stage4/R2/replay/second seed.
