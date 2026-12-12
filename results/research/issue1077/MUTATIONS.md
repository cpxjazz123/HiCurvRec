# Issue #1077 mutation sentinels

All five required mutation classes are killed by candidate tests.

| # | mutation | killed by |
|---|---|---|
| 1 | `g=0` returns a nonzero residual or a rebuilt SVD | `test_g0_is_bitwise_phase1`, `test_mutation_g0_nonzero_residual_is_killed` |
| 2 | L1/L2 target changed while L3 is active | `test_mutation_l1_l2_changed_is_killed` (real `np.array_equal`) |
| 3 | target digest unchanged when coordinates change | `test_mutation_target_digest_changed_is_killed` |
| 4 | negative/non-positive kernel entries | `test_mutation_negative_kernel_is_rejected` (`invalid K_geo adjacency`) |
| 5 | non-deterministic target construction | `test_mutation_nondeterminism_is_killed`, `test_non_deterministic_source_is_rejected` |
| 6 | graph-curvature symbol re-enters the mechanism | `test_mutation_forbidden_source_is_killed`, `test_source_has_no_non_manifold_curvature` |
| 7 | the source reverts to v26 L1 wiring | `test_v33fix_wiring_has_no_v26_or_graph_curvature` |
