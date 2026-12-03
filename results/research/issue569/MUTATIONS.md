# Issue #569 mutations and dedicated tests

| mutation | test | expected |
|---|---|---|
| set `c*=0` | `test_zero_curvature_is_bitwise_weight_one`, `test_zero_curvature_adjacency_is_the_motif_adjacency` | kernel exactly one; adjacency unchanged |
| zero-curvature target | `test_zero_curvature_target_rows_match_graphcoord_baseline` | target rows equal #501 within `1e-10` |
| change one curvature block | `test_kernel_weights_are_positive_and_curvature_sensitive` | positive, monotone, not all one |
| same-degree topology | `test_same_degree_topology_changes_kernel_weights` | different positive edge weights |
| detach calibration | `test_calibration_curvature_gradcheck` | `gradcheck` passes |
| target hash/path mutation | `test_the_candidate_target_is_hash_bound` | identity hash mismatch rejected |
| zero graph-loss weight | inherited `test_zero_weight_is_the_baseline_path` | exact zero objective |
