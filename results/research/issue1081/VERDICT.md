# Issue #1081 verdict - NEGATIVE_STOP (v34 delayed L3)

| metric | Phase 1 | v26 | v33fix | v34 | v34 - Phase 1 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 2,092 | **1,665** | **-471** |
| R@10 | 0.0862264 | 0.0836428 | 0.0844502 | **0.06721298** | -0.0190134 |
| L1 survived | 11,604 | 12,290 | 10,596 | **9,339** | **-2,265** |
| L2 survived | 3,732 | 4,235 | 3,366 | **2,688** | **-1,044** |
| L3 survived | 2,788 | 2,729 | 2,630 | **2,138** | **-650** |
| L3\|L2 | 0.7471 | 0.6444 | 0.7813 | **0.7954** | +0.0483 |

The delay did not preserve L1/L2. Phase A loss was exactly zero before epoch 500,
yet the final SID collapsed (L1 9,339). The issue's negative condition is met
and its pre-registered escalation says: **stop the L3 residual family** when full
is still low.

## Stage2

- run `stage2_037054dbc32543f59411119197766942`; SID sha256 `3839f4947d59c20f2c54928725b1d5a224947dd48c3948597a2d9e99daeb0d3e`.
- collision `0.04686555130014114`; Phase A l3 loss 0.0; Phase B final `1.7419669984519714e-05`.
- L1/L2 target bitwise Phase-1; export `differing_items=0`.

## Stage3

- 150 epochs; `Dec-12-2026_12-46-36`; `rank_mismatches=0`; trace rows 24,772.
- `test_final.json` sha256 `f64b1ea33a818958eae0c7a207ae9a4b90523aaae15f995d4456fe5b9e309208`; checkpoint `745f4d3c9e2e92fc...`.
- Stage2 hashes unchanged during Stage3 (`changed=0`).

## Decision

**NEGATIVE_STOP — stop the L3 residual family.** No successor arm, no Stage4/R2/replay/second seed.
