# Issue #1069 report - v29 recip pilot

## Stage2

Single-card 1000 epochs; SID `bca73beca653d2be8ff17c5a8e59057efc06319807ad6ffe66cb83eedfd0865c`;
collision 0.0458577 (exactly v26); 55 L3 tokens changed; L1/L2 bitwise v26.
Export check: 0 differing items.

## Stage3

150 epochs, single-card; trace 24,772 rows, `rank_mismatches=0`.
Full hits **1808**, R@10 **0.0729856**, L3|L2 **0.6853**.

## Decision

**NEGATIVE.** Below v26 2,072 and Phase 1 2,136; collision constraint held but
L1/L2 survival dropped. Stop; no Stage4/R2/replay/second seed.
