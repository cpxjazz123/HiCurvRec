# QuaSID Eq. (5b) reduction (issue #687)

- candidate: `a925b9b6d28a40ccb9e77ebf3d0e3ad85016e512` config `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2603.00632v1
- verdict: **ALIGNED**

| behaviour | passed |
|---|---|
| eq5b_value_matches_the_per_item_layer_reference | True |
| eq5b_scale_is_layers_times_dimension_over_the_old_mse | True |
| levels_carry_different_errors | True |
| direct_gradients_match_before_clipping | True |
| stopped_sides_stay_zero | True |
| swing_source_and_score_unchanged | True |
| dual_tower_mask_and_both_side_gradients_unchanged | True |
| cvpm_and_hamr_full_collision_unchanged | True |
| only_the_quantisation_reduction_files_changed | True |
