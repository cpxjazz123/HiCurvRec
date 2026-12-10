# Run log

- 2026-12-10: read #1017; INFRA_MODE FROZEN; mechanism scope = recip SVD repair + capacity guard coverage.
- Solver probe `solver_probe.py`: arpack failed 31/32 after 87.11 s; propack converged in 0.71 s; valid=2052.
- Implemented `truncated_svd_with_solver` (propack, fixed v0; dense valid-submatrix fallback) and recorded `svd_solver`.
- Added `l1_guard_capacity.py` and its regression test to wedge/m4/m3/ffl (recip already had them).
- Updated the recip test from fail-closed to deterministic active g>0 (digest equality, valid=2052, solver=propack).
- No Stage2/SID/Stage3/Stage4 command was run.
