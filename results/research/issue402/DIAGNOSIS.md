# Issue #402 - curvature-reweighted GraphCoord supervision

## Observation

R2 170 curvature-head candidate R@10 0.088729. GraphCoord-only 686 hits; curvature-only 334.
GraphCoord-only rows first drop at L1 355, L2 199, L3 13, final beam 3, and 116 survive as full SIDs
but miss Top-10. The 355 L1 rows have mean degree-corrected curvature -0.4311 versus +0.1288 for
1,864 common hits. This is a prior, not a causal claim.

## Hypotheses

| id | explanation | status |
|---|---|---|
| H1 | Low-curvature items need stronger coordinate supervision; a separate curvature head diluted the 32-d target. | SUPPORTED (prior from #397 rows) |
| H2 | The curvature head itself caused the drop, not the loss allocation. | UNTESTED before this issue; removing the head and reweighting isolates it. |
| H3 | Uniform per-item coordinate weighting ignores graph transport. | UNTESTED; w=1-0.2tanh(c) with global-mean normalisation. |

## Six pre-training questions

1. Problem: curvature-head ablation lost 355 GraphCoord-only rows at L1 with low curvature.
2. Evidence: per-row curvature means -0.4311 vs +0.1288 on the same trajectories.
3. Mechanism: keep the original single 32-d readout and weight each item's Huber by
   `1-0.2 tanh(c_i)`, normalised to mean 1 over common valid items.
4. Difference: no second head, no paired loss, same target/ramp/cap; only existing coordinate loss weights.
5. Metric: Stage3 R@10 against GraphCoord 0.102939 and curvature-head 0.088729; weight range/mean,
   missing-curvature count, constant-weight equivalence, gradient response.
6. If it fails: the L1 association is not actionable by reweighting; H1 is refuted for this weight map.
