# Issue #646 diagnosis (OverlapDampedCurvKernelRQ, graphwedge)

## Result
- Jaccard distribution: `q10=0`, `q50=0.010249`, `q90=0.047170`, `mean=0.017489`; graphwedge is sparse/tree-like, damping is weak as expected.
- Stage2 `final_collision=0.035779`; Stage3 `2,460 / 24,772`, `R@10=0.0993057`; gate A `2,481` **FAIL** by 21.
- vs #501 `+9`; vs #612 `-51`; vs #579 `-150`.
- L1 `12,128`, L2 `8,000`, L3 `1,359`, full-SID `825`.

## Interpretation
The Jaccard damping is active and correctly near-identity on graphwedge (`mean phi=0.0175`), so this run approximates the #579 double-kernel but with a single-scale damped sphere kernel. It gains only `+9` over the Euclidean baseline and remains 150 below #579: the single-scale sphere form loses the L3 gain of the two-scale kernel. Damping is not the missing lever on graphwedge.
