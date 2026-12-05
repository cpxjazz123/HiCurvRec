# QuaSID last-layer hard codes (issue #688)

- candidate: `faa5692ad0f553d2c4f18a0737c21279234b09e8` config `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2603.00632v1
- verdict: **ALIGNED**

| behaviour | passed |
|---|---|
| old_training_code_differs_from_eval_export | True |
| new_training_code_is_the_per_item_argmin | True |
| permuting_the_batch_recovers_by_item_id | True |
| hamming_eligibility_changes_with_the_corrected_code | True |
| quantisation_value_changes_only_through_the_corrected_code | True |
| real_training_hamr_and_eval_codes_match_the_reference | True |
| train_and_eval_values_and_gradients_now_match | True |
| eq5b_reduction_unchanged | True |
| swing_dual_tower_and_cvpm_regressions | True |
| only_the_last_layer_selection_changed | True |
