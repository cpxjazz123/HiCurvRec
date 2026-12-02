# Issue #471 mutation / control record

| Mutation or control | Expected detection | Evidence |
|---|---|---|
| Make the induced CSR asymmetric | `normalized_cut_partition` refuses non-symmetric input | `tests/test_mutation.py::test_asymmetric_graph_mutation_is_rejected` |
| Remove the single K5+K5 bridge | cut line becomes zero-cross component partition, distinct from the 5+5 Fiedler split | `test_removing_bridge_changes_the_cut_line` |
| Raise threshold above every cluster size | bitwise baseline KMeans path | `test_threshold_control_switches_the_branch`, `test_centers_are_deterministic_and_zero_path_matches_baseline_kmeans` |
| Replace encoded features with NaN | initializer refuses non-finite input | `test_nonfinite_features_are_rejected` |
| Remove the center-count compression | `actual_centers` would exceed 256; test asserts 256 and no duplicates | `test_one_overloaded_cluster_splits_and_total_stays_fixed`, `init_evidence.json` |
| Remove the explicit first-center hook | baseline/custom initialization diverges | `test_custom_first_centers_match_baseline_initialization` |
| Change loss or gradient path | equivalence receipt differs | `test_loss_and_gradient_equal_after_equivalent_initialization`, `loss_invariance.json` |
