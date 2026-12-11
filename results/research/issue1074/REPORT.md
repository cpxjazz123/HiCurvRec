# Issue #1074 report - v32 recip pilot

## Stage2

Single-card 1000 epochs; SID `5e65664cc289794bf4c3bb7233ebb8b6aa8b6690ee99f9271caa4c4e81fbc0f8`;
collision 0.0497883 (v26 0.0458577); trigram max bucket 11 (v26 13); prefixes 6,090.
Export check 0 differing.

## Stage3

150 epochs, single-card; trace 24,772 rows, `rank_mismatches=0`.
Full hits **1881**, R@10 **0.0759325**, L3|L2 0.7083.

## Decision

**NEGATIVE.** Below v26 2,072 and Phase 1 2,136. Stop; no Stage4/R2/replay/second seed.
