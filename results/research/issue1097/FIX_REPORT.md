# Issue #1097 fix report - v39 audit defects

All three audit defects are fixed in the existing v39 tree; no new mechanism,
no model change, no training.

## D1 - gate must use node scalars

`nodepot_edgeweight.build_targets` now computes
`c = node_curvature(calibration)` first and calls
`gate_value(g, c)`.  A calibration with non-zero 4-vector curvatures but
`raw=0` (all node `c_i=0`) returns gate=0 and loads the frozen Phase-1 target
bitwise.  Covered by `test_gate_uses_node_scalar_zero`.

## D2 - k64 target construction

The gate=1 path now calls `k64_coords.build_arrays(W', ...)` (k=64 with
degenerate-subspace canonicalization) instead of `zero_diag.build_arrays`
(k=32).  The only change from Phase 1 is therefore `W'=W⊙K`.
`test_k64_construction_matches_phase1_target` verifies
`k64_coords.build_arrays(reciprocal_adjacency(graph))` equals the frozen
Phase-1 target bitwise (`svd_k=64`).

## D3 - K diagonal

`edge_kernel` explicitly sets `K_ii=0` and validates only off-diagonal entries
in `(0,1]`.  `test_kernel_diagonal_explicit_zero` covers it.

## Verification

- candidate suite: **79 passed** (was 76; +3 defect tests)
- 4-rank gloo DDP: `DDP_OK world=4`
- `model/*.py` 4/4 identical
- frozen target/calibration/graph SHA unchanged
- no Stage2/SID/Stage3/Stage4/R2

Evidence: `pytest_candidate.log`, `ddp_smoke.log`, `BASELINE_MANIFEST.json`.
