# Issue #476 mutation / control record

| Mutation or control | Expected detection | Evidence |
|---|---|---|
| L2 members grouped by L1 parent | global-member test sees one global L2 set across two L1 labels | `test_global_l2_members_are_not_grouped_by_l1_parent` |
| L1 initialization changed by L2 split | L1 weights differ | `test_l1_initialization_is_untouched_by_l2_candidate` |
| `hetero` is not distinct L3 subcodes / size | hand labels give 1/40, 1, 1/30 | `test_hetero_and_eligibility_are_size_and_median_only` |
| Size-only trigger | medium heterogeneous code must be selected instead of largest homogeneous | same test |
| Close centers without cross edges | structural selector must reject them | `test_structural_selector_ignores_close_centers_without_edges` |
| Far centers with dense cross edges | structural selector chooses that pair | same test |
| K5 bridge cut | 5/5, cross=1, ncut=2/21 | `test_k5_bridge_is_split_between_the_two_cliques` |
| No eligible code | baseline KMeans centers bitwise | `test_centers_zero_path_and_real_split_conservation` |
| Center count > 256 | split-only/merge-only/both receipts and duplicate check | `init_evidence.json` |
| Loss/gradient path change | equality receipt differs | `loss_invariance.json` |
