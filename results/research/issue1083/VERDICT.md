# Issue #1083 verdict - NEGATIVE_STOP (v35 gated L1 + L3)

| metric | Phase 1 | v26 | v35 | v35 - Phase 1 | v35 - v26 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | **2,107** | **-29** | **+35** |
| R@10 | 0.0862264 | 0.0836428 | **0.08505571** | -0.0011707 | +0.0014128 |
| L1 survived | 11,604 | 12,290 | **12,200** | +596 | -90 |
| L2 survived | 3,732 | 4,235 | **4,345** | +613 | +110 |
| L3 survived | 2,788 | 2,729 | **2,827** | +39 | +98 |
| L3\|L2 | 0.7471 | 0.6444 | **0.6506** | -0.0965 | +0.0062 |

v35 restored L1/L2 (near v26, above Phase 1) but **full is still 29 below Phase 1** and the L3|L2 transition fell below Phase 1. The issue's positive gate (`full > 2,136`) is not met; the pre-registered escalation is **stop the "L1 prior + L3 residual" combination family**. No successor arm.

## Stage2

- run `stage2_e3f0074cf3d148529f87df8388ce4f9f`; SID sha256 `667e5a1fee1fc1c30f1af74d9f722f4f963516ee2abac60afc23c521cad7f86b`.
- collision `0.04747026809111066`; gate `1.0`; v26 L1 enabled strength `0.1`; L3 residual active.
- L1/L2 target bitwise Phase-1; export `differing_items=0`.

## Stage3

- run `Dec-12-2026_14-17-16`; `rank_mismatches=0`; trace rows 24,772.
- `test_final.json` sha256 `dc7417549c7f4a3eb6bbc464bbbe7f1293127b16534df1c5feb8db07f36d22e9`; checkpoint `6bb191b51e0f1335...`.
- Stage2 hashes unchanged during Stage3 (`changed=0`).

## Decision

**NEGATIVE_STOP.** Stop the v26-L1 + L3-residual combination family. No Stage4/R2/replay/second seed; no successor arm.
