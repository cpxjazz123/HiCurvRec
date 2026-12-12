# Issue #1128 diagnosis - v53 L1-only coarsening

## Prior v52 result (#1127)

| metric | Phase 1 | v52 | delta |
|---|---:|---:|---:|
| full | 2,136 | 1,957 | -179 |
| L1 | 11,604 | 10,024 | -1,580 |
| L2 | 3,732 | 2,889 | -843 |
| L3 | 2,788 | 2,464 | -324 |
| L2|L1 | 0.3216 | 0.2882 | -0.0334 |
| L3|L2 | 0.7471 | 0.8529 | +0.1058 |

Stage2 collision `0.0576497`; occupancy L1 `245/194`, L2 `254/341`,
L3 `256/98`; L2 max bucket 341 indicates concentration. Stage3 was single-card,
150 epochs, COUNT_ONLY, no Stage4/R2/replay.

## v53 hypothesis

Keep only L1 coarsened (`G²Z`), reset L2 and L3 to full `Z`; this should let L2
carry residual detail without the v52 L2 smoothing and reduce L3 overproduction.

## Boundary

First-stage only. No training.
