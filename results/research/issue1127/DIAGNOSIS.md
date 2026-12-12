# Issue #1127 pre-run diagnosis

## Prior result

#1125 v51b: full 1,776, L1 9,716, L2 2,814, L3 2,255; protocol valid,
negative. L1 remains the largest loss and L1->L2 transfer is below Phase 1.

## v52 hypothesis

L1 target `G^2 Z` should be coarser than L2 `GZ`, while L3 retains `Z`.
Prefix losses on Q1/Q2/Q3 sharing one head should let L1 learn coarse structure
and L2 learn residual structure. L1/L2 are restricted to beta>0 rows.

## Six admission questions

1. Problem: L1/L1->L2 regression under v51b.
2. Evidence: v51b L1 first-loss 15,056; `L2|L1=0.2896` vs Phase1 0.3216.
3. Mechanism: nested `G^2/G/I` targets with prefix loss.
4. Difference: L1 target is coarser; target/loss are layer-specific; no new
   parameters or head.
5. Metric: full/L1 and layer hits; main full >2,136.
6. If negative: record layer diagnostics; next hypothesis is another
   non-parameter layer-specific target, not beta/tuning.

## Boundary

No training in this first-stage issue.
