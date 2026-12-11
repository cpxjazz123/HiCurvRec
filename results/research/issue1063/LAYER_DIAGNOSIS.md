# Issue #1063 layer diagnosis

Source: same-run `decode_trace.npz`; no replay.

## Raw counts

| layer | Phase 1 | v25 | v26 | v26 - Phase 1 | v26 - v25 |
|---|---:|---:|---:|---:|---:|
| L1 survived | 11,604 | 10,309 | **12,290** | **+686** | +1,981 |
| L2 survived | 3,732 | 3,325 | **4,235** | **+503** | +910 |
| L3 survived | 2,788 | 2,543 | 2,729 | -59 | +186 |
| full hit@10 | 2,136 | 2,028 | **2,072** | -64 | +44 |

## Conditional retention

| transition | Phase 1 | v25 | v26 |
|---|---:|---:|---:|
| L2 \| L1 | 0.32161 | 0.32253 | 0.34459 |
| L3 \| L2 | 0.74705 | 0.76481 | 0.64439 |

## Interpretation

1. The v26 L1 cost signal **works as intended at L1**: 12,290 survivors, +686 over
   Phase 1 and +1,981 over v25. L2 also improves (+503 vs Phase 1).
2. The failure moved to L3 refinement: `L3|L2` falls from 0.7471 (Phase 1) to
   0.6444 (-0.1027), so the larger L1/L2 survivor sets are not converted into
   full SIDs. Full hits are 2,072, still -64 vs Phase 1.
3. v26 is +44 full and +1,981 L1 over v25, so it is a real improvement over v25,
   but it does not meet the issue's positive criterion (`full > 2,136`).
4. Negative branch: stop. No other motif, Stage4, R2, replay, second seed, or
   repeated run. The next mechanism should preserve the L1 gain while restoring
   L3 conditional retention, not change the L1 cost again.
