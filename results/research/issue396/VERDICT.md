# Issue #396 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| expmap zero gradient | analytic scale, finite | test `test_zero_vector_gradient_is_analytic_scale` | PASS |
| coincident distance/loss | zero and finite gradient | `test_coincident_distance_and_loss_have_finite_gradients` | PASS |
| near coincidence | matches FP64 reference | `test_near_coincident_matches_float64_reference` | PASS |
| boundary | finite gradient | `test_boundary_gradient_is_finite` | PASS |
| normal region | forward+gradient match old formula | `test_normal_region_matches_reference_value_and_gradient` | PASS |
| real path | finite loss | four-rank one-epoch smoke | PASS |
| formal run | pre-fix result preserved and reported | R2 169, #394 VERDICT | PASS |

No retrain: the issue requires preserving the original formal run; the fixed loss is validated on real entry and
deterministic examples. The original #394 result must be cited as produced by trainer `26704766b7...`; the current
tree is `26704766b762d309e1a26ce5ca558d83a7cc3c18c8d15e067f43c44dc56ef5f7`.
