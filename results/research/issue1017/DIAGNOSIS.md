# Diagnosis

## Symptom
`build_target(..., gain>0)` for the recip same-target candidate raised
`ArpackNoConvergence` at rank 32 on the Phase 1 k64 diffusion matrix:
10,001 iterations, 31/32 eigenvectors converged. `g=0` was unaffected because
it loads the frozen Phase 1 arrays.

## Root cause
`graphcoord.truncated_svd` hard-coded the default ARPACK solver. The diffusion
matrix is valid (9,922 rows, 108,508 non-zeros, 2,052 valid rows, finite
entries); the failure is that ARPACK does not deliver the 32nd vector within
10,000 iterations on this spectrum.

## Competing hypotheses
1. H1 solver-specific convergence failure (confirmed: propack converges in 0.71 s).
2. H2 nondeterminism in the replacement solver (refuted: two builds have identical
   coordinates and `content_digest`).
3. H3 the repair changes the valid support (refuted: valid = 2,052, equal to Phase 1).
4. H4 dense fallback needed (not exercised; implemented for robustness).
5. H5 capacity guard is motif-specific (refuted: unchanged guard passes in all five).

## Fix
`truncated_svd_with_solver` uses propack with the existing fixed `v0`, falls
back to a dense SVD of the valid submatrix, and records `svd_solver` in the
target identity. No mechanism constant, hyperparameter, or `model/*.py` changed.
