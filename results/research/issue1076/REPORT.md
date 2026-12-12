# Issue #1076 report - v33 recip pilot

## Stage2

Single-card 1000 epochs; SID `b648ddd929ca204a248c716ff1b121c8c2d4a362b5905a49f0f56e95f80a1897`;
collision 0.0491836 (v26 0.0458577); L3 max bucket 88 (v26 97); ON target digest
`c8b1fffa3ba09fa8125fdc1a5e132f22651f6d374d486ba52fd9e9a3c42d41c7`; export check 0 differing.

## Stage3

150 epochs, single-card; trace 24,772 rows, `rank_mismatches=0`.
Full hits **2021**, R@10 **0.0815840**, L3|L2 0.7122.

## Decision

**NEGATIVE.** Best post-v26 result but below v26 2,072 and Phase 1 2,136. Stop; no
Stage4/R2/replay/second seed.
