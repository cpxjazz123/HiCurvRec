# recip `g>0` solver repair

## Diagnosis
`GC.truncated_svd` used `scipy.sparse.linalg.svds` with the default ARPACK
solver. On the Phase 1 k64 reciprocal diffusion matrix (9,922 rows, 108,508
non-zeros, 2,052 valid rows) rank 32 stopped after 10,001 iterations with
31/32 vectors converged. The failure is solver convergence, not a degenerate
target: the matrix is finite and has 2,052 valid rows.

## Measured solvers (same matrix, fixed seed 42, tol 1e-10, maxiter 10,000)
| solver | result | time |
|---|---|---|
| arpack | `ArpackNoConvergence`, 31/32 | 87.11 s |
| propack | converged, rank 32 | 0.71 s |
| lobpcg | not needed (probe stopped after propack succeeded) | - |
| dense valid submatrix | fallback implemented (2,052x2,052) | ~32 MiB, not exercised |

## Accepted path
`truncated_svd_with_solver` tries propack with the fixed `v0`; on any exception
it falls back to a dense SVD of the valid submatrix and embeds the coordinates
back into the full row space. The solver name is recorded as `svd_solver` in
the target diagnostics/identity.

## Result
- `svd_solver = propack`, `rank = 32`, `valid = 2052`.
- First build 5.6 s; second build 0.83 s.
- `content_digest = e732bfaa41e7f832...` (identical across both builds).
- `kernel_min = 0.9900498340719828`, `kernel_max = 1.0100431106925447`,
  all weights finite and positive; zero diagonal preserved.
- `g=0` still returns the frozen Phase 1 arrays and digest.
