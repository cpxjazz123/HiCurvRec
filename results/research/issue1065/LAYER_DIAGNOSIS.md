# Issue #1065 layer diagnosis

Source: same-run `decode_trace.npz`; no replay.

## Raw counts

| layer | Phase 1 | v26 | v27 | v27 - Phase 1 | v27 - v26 |
|---|---:|---:|---:|---:|---:|
| L1 survived | 11,604 | 12,290 | 11,717 | +113 | -573 |
| L2 survived | 3,732 | 4,235 | 3,904 | +172 | -331 |
| L3 survived | 2,788 | 2,729 | 2,538 | -250 | -191 |
| full hit@10 | 2,136 | 2,072 | 1,904 | -232 | -168 |

## Conditional retention

| transition | Phase 1 | v26 | v27 |
|---|---:|---:|---:|
| L2 \| L1 | .32161 | .34459 | .33319 |
| L3 \| L2 | .74705 | .64439 | .65010 |

## Interpretation

1. The v27 gated L3 bias did **not** recover L3|L2: 0.6501 vs Phase 1
   0.7471 (+0.0057 vs v26, still -0.097 below Phase 1).
2. It also reduced L1 and L2 relative to v26 (L1 -573, L2 -331), even though
   the L1 code path was unchanged; the L3 change alters training dynamics and
   the SID partition. Full hits fall to 1,904 (-232 vs Phase 1, -168 vs v26).
3. The L3 cost bias is therefore insufficient and destabilizing. The negative
   branch stops this line; do not run another seed or motif.
4. Next mechanism must address the L3 bottleneck without perturbing the L1/L2
   training trajectory (e.g. a post-L2 refinement stage or a codebook-level L3
   calibration, not an L3 distance bias during joint training).
