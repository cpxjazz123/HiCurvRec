# Issue #640 diagnosis (LearnableKappaSpaceRQ v2, graphwedge)

## Fix
- Unified `mobius_add` to the sign-exact stereographic formula; removed the wrong positive-curvature numerator.
- Removed the incorrect `tanh` input clamp in the negative `exp_zero`; removed the incorrect `atan` input clamp in the positive `log_zero`.
- New regression tests: inverse zero residual for `kappa in {-0.4,-0.05,0,0.05,0.4}` and `log(exp(v))=v` for `{-0.4,0,0.4}` all pass.

## Result
- Final `kappa=0.00010064` (`theta=0.00020128`), essentially at the zero-curvature fixed point.
- Stage2 `final_collision=0.030740`; Stage3 `2,433 / 24,772`, `R@10=0.0982157`; gate A `2,481` **FAIL** by 48.
- vs #501 `-18`; vs #612 `-78`; vs #579 `-177`.
- Compared to defective #638: `+89` hits, collision `0.0477 -> 0.0307`, full-SID first-loss `1,289 -> 706`.

## Interpretation
The math fixes are real and improve the branch substantially over #638, but the corrected loss still lands 18 below the Euclidean baseline when kappa stays near zero. A near-zero learned curvature with a Huber tangent residual is not equivalent to the Euclidean baseline in the trained SID/Stage3 pipeline; the remaining gap is in training-pipeline equivalence, not the manifold formulas.
