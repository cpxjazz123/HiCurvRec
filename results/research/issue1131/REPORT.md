# Issue #1131 report - v54 combined-heat pilot

## Result

**NEGATIVE.** One authorized single-card run; no Stage4/R2/replay/multi-seed.

| metric | v54 | v53 | v52 | Phase 1 |
|---|---:|---:|---:|---:|
| full | 2,013 | 1,725 | 1,957 | 2,136 |
| L1 | 10,605 | 8,589 | 10,024 | 11,604 |
| L2 | 3,286 | 2,521 | 2,889 | 3,732 |
| L3 | 2,588 | 2,159 | 2,464 | 2,788 |
| L2\|L1 | 0.3099 | 0.2935 | 0.2882 | 0.3216 |
| L3\|L2 | 0.7876 | 0.8564 | 0.8529 | 0.7471 |
| recall@10 | 0.081261 | 0.069635 | 0.079001 | 0.086226 |

First losses: L1 `14,167`, L2 `21,486`, L3 `22,184`.
`stage3_count_only=true`, `n_eval=24,772`.

## Stage2

- run `stage2_886e6e2df80b4fbfacd9f750cea69517`; exit 0; 1000 epochs; single card.
- SID SHA `bddf4fac...`; collision `0.04202781697238456`.
- occupancy: L1 `253/141`, L2 `256/258`, L3 `256/130`.
- binding `b5763fa6...`; layer record `c921f5e9...`.
- Stage2 unchanged after Stage3: manifest diff exit 0, zero lines.

## Interpretation

v54 recovers most of v53's losses: +288 full, +2,016 L1, +765 L2, +429 L3.
It also improves the conditional ratios relative to v52/v53, but
`L3|L2=0.7876` is still above Phase 1 `0.7471`, and full/L1 remain below
Phase 1. The uniform zero-mode anchor is directionally valid; one run is not
positive under the pre-registered rule.

## Boundaries

No tuning, no repeat seed, no Stage4/R2/replay. `full-SID first-loss` and
per-layer zero-hit proportions are unavailable under COUNT_ONLY.
