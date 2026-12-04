# Issue #613 diagnosis (R6, alpha = 2.00)

## Result
- `graphwedge` Stage2 collision `0.039811`; SID gate pass.
- Stage3 `2,418 / 24,772` hits (`R@10=0.097610`), below gate A `2,481`.
- vs R4 alpha=0.75 `2,511`: -93 hits.
- vs R5 alpha=1.00 `2,610`: -192 hits.
- vs R1 alpha=0 `2,498`: -80 hits.

## Hypothesis decision
**H2 supported, H1 rejected.** Increasing positive-subspace weight to
`alpha D_+^2 = 9.79%` does not hold the high plateau; it drops below even R1.
The high score at `alpha=1.0` depends on the exact product-manifold full
geodesic distance, not merely on a >5% positive-subspace energy share.
First loss: L1 `12,396`, L2 `7,666`, L3 `1,466`, full SID `826`.

No graphm3 run: all-positive curvature makes alpha mathematically inactive.
