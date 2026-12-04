# Issue #597 diagnosis

`#595` drove graphm3 L1 first failure to 11,494 but L2 to 9,131 (`L2|L1=0.3123`), showing that a
shared Euclidean L2 codebook sees residuals from L1 buckets with different radial/tangent scales.
The candidate root cause is cross-bucket tangent-space mismatch. Competing explanations are the
frozen assignment/decoder bottleneck and over-regularization by curvature.

The conformal transport path changes only the L2/L3 residual coordinates, preserves volume and
keeps the zero-curvature path exact. Tests pin the algebra and gradients; A/B gates decide whether
the mismatch is binding. No seeds or ablations.

## Six answers
1. Cross-bucket L1→L2 tangent mismatch.
2. L1 improves while L2 regresses in `#595`; curvature gives different local scales.
3. Parallel transport scales residuals before the shared Euclidean codebooks.
4. Bounded curvature plus volume normalization, unlike the Möbius residual stack.
5. Gate hits, curvature trajectory, `hat(lambda)` distribution, L2/L3 first failure.
6. Whether transport helps or is neutral/negative; any outcome updates the allocation hypothesis.
