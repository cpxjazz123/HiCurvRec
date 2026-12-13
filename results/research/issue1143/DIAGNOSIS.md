# Issue #1143 diagnosis - v59b

## M1 resolved

The earlier v59 implementation used up to 20 ICM sweeps with capacity 172.
v59b uses exactly one lexicographic pass of pair swaps: strict objective
decrease, each item at most once, no capacity, no second pass. Pair swaps
preserve every bucket count. The diagnostic records `passes=1`.

## M2 resolved

v59 built centers from the Phase 1 L1 buckets themselves. v59b fits KMeans on
the encoder latents of the **first-occurrence fit split** only and evaluates the
disjoint late split. Fit/eval are 1,026/1,026 with split SHA `915d5751...`;
center SHA `b588cf19...`. The Phase 1 L1 partition is not used to build centers.
Limitation: the Phase 1 encoder was itself trained on all items.

## Pre-check result

- Graph: 3,578 edges, 2,052 nodes; `rho(c,degree)=0.320686`.
- `eta=0.0236572420`.
- Observed: cut `946.880647 -> 953.715148`, reduction **-0.00721791095**;
  reassigned `150/1,026 = 0.1461988304`; one pass.
- Global controls: cut mean `-0.00400596`, max `0.00386654`, p `0.903494`.
- Degree controls: cut mean `-0.00701794`, max `-0.00355738`, p `0.549085`.
- Pooled `p=0.726062`; advantage `-0.01108445`.
- Moved-set Jaccard: global `1.0`, degree `1.0`.

All four gates fail:

| gate | value | pass |
|---|---:|---|
| reassigned in `[0.03,0.10]` | 0.146199 | no |
| advantage >= 0.02 | -0.011084 | no |
| p < 0.05 | 0.726062 | no |
| degree Jaccard <= 0.80 | 1.000000 | no |

## Interpretation

The exact solver and independent cost model do not produce a curvature-specific
L1 cut signal. The observed cut **increases** while distortion decreases, the
reassignment is above the upper bound, and the moved set is exactly achievable
by degree-matched reweightings (Jaccard 1.0). This is the pre-registered
`PREFIX_CHANNEL_CLOSED` branch, not a tuning failure.

The absolute affinity `exp(-|Fhat|)` has `rho=0.320686` with degree; even under
the degree-matched null, the observed result is negative, so the closure does
not depend on the degree confound. No `eta`, clip, solver, split or threshold
was tuned.
