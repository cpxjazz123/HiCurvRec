# Issue #394 - hyperbolic readout diagnosis

## Observed failure

- GraphCoord R2 163: Recall@10 0.102939.
- Corrected induced-role readout R2 168: Recall@10 0.091716.
- Role-only hits 363; GraphCoord-only hits 641. At least 309 GraphCoord-only rows lose the
  first code at L1, and 304 have the correct first code outside the beam's top 20.
- This is an observation, not a root cause.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | Euclidean regression on 32-d diffusion coordinates gives a readout whose first code is less predictable than GraphCoord's linear readout. | SUPPORTED | #391 SID: 363 exclusive hits vs 641; first-code ranking loss dominates. |
| H2 | The corrected induced-role target itself is noisy or mis-scaled, so any readout is harmed. | INCONCLUSIVE | Target exhaustive/permutation tests pass; no direct noise measurement. |
| H3 | SID collision or capacity, not readout geometry, explains the drop. | REFUTED for the comparison | #391 collision 0.0212 vs GraphCoord 0.0213; same codebook/exports. |
| H4 | Fixed curvature -1 Poincare geometry changes the first-code ranking enough to recover GraphCoord-only hits without changing the public SID path. | UNTESTED | This issue. |

## Six pre-training questions

1. Problem: corrected role supervision loses 641 GraphCoord hits, mostly at the first code.
2. Evidence: #391 SID and per-row first-code analysis above.
3. Mechanism: map the same readout and frozen target into a fixed -1 Poincare ball, optimize
   Huber geodesic distance; only the readout geometry changes, not target, Sinkhorn or SID.
4. Difference from #391: same target/weights/readout input, Euclidean loss replaced by a
   bounded-radius hyperbolic metric with a frozen global scale.
5. Metric: Stage3 Recall@10 against GraphCoord 0.102939 and role 0.091716; also target and
   prediction radius-clamp fractions, finite gradients, five-role target invariants.
6. If it fails: distinguish geometry from target noise; H4 becomes REFUTED for this fixed
   curvature/scale and no longer needs repeating without a new geometric parameterization.
