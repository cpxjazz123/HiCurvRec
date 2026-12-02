# Issue #474 mutation / control record

| Mutation or control | Expected detection | Evidence |
|---|---|---|
| Old `4x-mean` size trigger | Selects the largest, homogeneous code; new hetero trigger selects the medium heterogeneous code instead | `test_hetero_trigger_prefers_the_heterogeneous_medium_code` |
| Default hetero threshold | H = median(hetero); exact old/new sets and differences are in `init_evidence.json` | `init_evidence.json`, `test_hetero_trigger...` |
| Close centers with no cross edges | Structural selector must not choose them | `test_structural_selector_ignores_close_centers_without_edges` |
| Far centers with dense cross edges | Structural selector chooses this pair by `x(p,q)` | same test |
| Asymmetric induced graph | normalized-cut partition refuses it | `test_asymmetric_graph_mutation_is_rejected` |
| Remove/alter K5 bridge | split changes from 5/5 cross=1 to a zero-cut component partition | `test_removing_bridge_changes_the_cut_line` |
| Zero-edge induced graph | unsplittable, original center kept | `init_evidence.json` (`code 99`, no_edges) |
| More splits than conservation permits | deterministic error; real 14 splits vs 14 structural merges | `init_evidence.json`, `tests/test_graphcut.py` |
| Non-finite features | initializer refuses | `test_nonfinite_features_are_rejected` |
| Loss or gradient path change | equivalence receipt differs | `loss_invariance.json`, `test_loss_and_gradient_equal...` |
