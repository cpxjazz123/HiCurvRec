# Issue #576 mutations

The deflation tests are in each candidate's `tests/test_deflation.py`; the
inherited `#572` mutation tests remain in `tests/test_graphcoord_mutation.py`
and `tests/test_graphm3.py` (or `test_graphwedge.py`).

| mutation | expected behavior | test |
|---|---|---|
| remove the stationary projector `P0` | top directions return to the plain `G` modes; deflated-top assertion fails | `test_deflation_removes_all_trivial_modes` |
| use a non-symmetric operator | symmetry check fails | `test_deflated_operator_is_symmetric` |
| omit the `(I-P0)` on the right | operator is not symmetric and the nullspace test fails | `test_stationary_vectors_are_in_the_deflated_nullspace` |
| skip standardization | `coords` of masked rows are non-zero / hash mismatches | `test_deflated_arrays_are_standardized_and_hashable` |
| alter the frozen target hash | trainer and identity test refuse to run | `test_candidate_target_is_hash_bound`; `train_rqvae.py` target check |
| zero curvature kernel | `kernel_adjacency` must equal the motif adjacency | `test_zero_curvature_kernel_is_the_motif_and_deflation_is_active` |

The full mutation runs are the candidate pytest suites reported in
`RUN_LOG.md`.
