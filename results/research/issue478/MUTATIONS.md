# Issue #478 mutation / control record

| Mutation or control | Expected detection | Evidence |
|---|---|---|
| No-edge high-hetero L2 code | Goes `structureless_kmeans`, density 0 | `test_structureless_fallback_for_eligible_code_with_no_internal_edges` |
| Same-size code with internal edges | Stays on graph/Fiedler branch | `test_same_size_code_with_internal_edges_stays_on_graph_branch` |
| Coverage accounting | fiedler + structureless + skipped = eligible; member sums equal | both branch tests, `init_evidence.json` |
| Fallback determinism | two runs equal | structureless test |
| L1 initialization changed | L1 weights differ | `test_l1_initialization_is_untouched_by_l2_candidate` |
| L2 merge uses distance | structural selector test fails | `test_structural_selector_ignores_close_centers_without_edges` |
| Zero path | baseline KMeans centers bitwise | `test_centers_zero_path_and_real_split_conservation` |
| Loss/gradient path | equality receipt differs | `loss_invariance.json` |
