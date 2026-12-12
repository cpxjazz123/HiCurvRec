# Issue #1085 verdict - POSITIVE (weak)

| metric | Phase 1 | v26 | v35 | v36 | v36 - Phase 1 | v36 - v26 |
|---|---:|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 2,107 | **2,142** | **+6** | **+70** |
| R@10 | 0.0862264 | 0.0836428 | 0.0850557 | **0.08646859** | +0.0002422 | +0.0028258 |
| L1 survived | 11,604 | 12,290 | 12,200 | **13,141** | +1,537 | +851 |
| L2 survived | 3,732 | 4,235 | 4,345 | **4,723** | +991 | +488 |
| L3 survived | 2,788 | 2,729 | 2,827 | **3,101** | +313 | +372 |
| L3\|L2 | 0.7471 | 0.6444 | 0.6506 | **0.6566** | -0.0905 | +0.0122 |

The #1084 pre-registered positive criteria are met: `full > 2,136`, L1/L2 above
v26, and L3|L2 improves over v35 (+0.0060). The result is weak: full exceeds
Phase 1 by only 6 hits, and L3|L2 remains below Phase 1 (0.7471). It also misses
the 0.66 expectation (0.6566), but that was a target, not the registered gate.

## Stage2

- run `stage2_5d798668b1d349f2a806971d4d01f13f`; SID sha256 `5ae0e600...`.
- gate `1.0`; v26 L1 strength 0.1; L3 bias strength 0.1; export `differing_items=0`.
- L3 SID collision `0.047873412618423705`.

## Stage3

- run `Dec-12-2026_15-33-14`; 150 epochs; `rank_mismatches=0`; trace 24,772 rows.
- `test_final.json` sha256 `f9a289dac37a4a521f33d723f045c86f3a73f3364195de575afdd7a4b9ef2d12`; checkpoint `11fb3a15eb31844a...`.
- Stage2 hashes unchanged during Stage3 (`changed=0`).

## Decision

**POSITIVE (weak).** Do not stop the family on this result; no Stage4/R2/replay/second seed.
