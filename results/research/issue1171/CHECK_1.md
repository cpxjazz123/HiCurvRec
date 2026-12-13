# Issue #1171 check

| item | result |
|---|---|
| v62 outcome | `NEGATIVE_VALID / V62_PREFIX_LEAK` |
| Stage2 run | `stage2_3727f119348042f7bfb443bf51dbb9a2` |
| actual Stage2 layout | single card, global batch `4096` |
| stale receipt field | `world_size=4` corrected in reconciliation |
| G1 / anchors / uniqueness | `0/0`, `0` mismatches, `9,922/9,922` |
| L1 / full | `10,364 / 1,897` |
| Phase-1 baseline | `11,604 / 2,136` |
| corrected L2/L3 baseline | `3,732 / 2,788` |
| corrected L2/L3 delta | `-598 / -397` |
| export tool SHA | `de17f784...` |
| v63 gate | written in `V63_GATE.md` |
| tracker | closed after review; no training authorized |
