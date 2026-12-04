# Issue #635 diagnosis (ProcrustesCurvFusionRQ, graphwedge)

## Result
- Gate: `rho0=0.919170`, `rho*=0.955869` -> `g_rank=0.454021`; `g_dist=0.405094`; `lambda=1.0`.
- Procrustes orthogonality error `2.66e-15`; mean row cosine `0.0652 -> 0.5329`; distances preserved.
- Stage2 `final_collision=0.040919`; Stage3 `2,473 / 24,772`, `R@10=0.0998305`; gate A `2,481` **FAIL** by 8.
- vs #501 `+22`; vs #612 `-38`; vs #579 `-137`; vs #604 `-138`.
- L2 first-loss improves to `7,745`, but L1 rises to `12,449` and L3 stays `1,318`.

## Interpretation
The gate and orthogonal alignment work as specified. Aligning the curvature target to the Euclidean frame before fusion is the problem: it raises row cosine but destroys the curvature-specific L1 discrimination, so the result is only +22 over the Euclidean baseline and far below unaligned #579. The strict λ=0 equivalence path is correct but untested by graphwedge (λ=1).
