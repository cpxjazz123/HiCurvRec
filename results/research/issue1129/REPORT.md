# Issue #1129 report - v53 L1-only curvature coarsening pilot

## Result

**NEGATIVE.** One authorized single-card run, no Stage4/R2/replay/multi-seed.

| metric | v53 | v52 | Phase 1 |
|---|---:|---:|---:|
| full | 1,725 | 1,957 | 2,136 |
| L1 | 8,589 | 10,024 | 11,604 |
| L2 | 2,521 | 2,889 | 3,732 |
| L3 | 2,159 | 2,464 | 2,788 |
| L2\|L1 | 0.2935 | 0.2882 | 0.3216 |
| L3\|L2 | 0.8564 | 0.8529 | 0.7471 |
| recall@10 | 0.069635 | 0.079001 | 0.086226 |

First losses: L1 `16,183`, L2 `22,251`, L3 `22,613`.
`stage3_count_only=true`, `n_eval=24,772`.

## Stage2

- run `stage2_7488643a241f4c73bae2d978a30d8599`; exit 0; 1000 epochs; single card.
- SID SHA `edf594ee...`; collision `0.0618826849`.
- occupancy: L1 `245/208`, L2 `254/361`, L3 `256/127`.
- binding `b1f8136b...`; layer record `5c13e137...`.
- Stage2 files unchanged after Stage3: manifest diff exit 0, zero lines.

## Interpretation

v53 kept the v52 L1 `G^2` coarsening and restored L2/L3 to full Phase 1 `Z`.
The L2 target reset did not help: L2 fell from 2,889 to 2,521, `L2|L1` stayed
near v52, and `L3|L2` stayed high. L1 itself dropped another 1,435 hits, so the
dominant failure remains L1; the L2/L3 degradation is not explained by the
`GZ` L2 target alone. The `G^2` L1 target is harmful in this single-card regime.

## Boundaries

No tuning, no repeat seed, no Stage4/R2/replay. `full-SID first-loss` and
per-layer zero-hit proportions are unavailable under COUNT_ONLY and recorded as
`NOT_AVAILABLE`.
