# QuaSID Swing positive pairs (issue #686)

- candidate: `1f00a92179460c9a14b2eed09afdd9e89e8360bc` config `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2603.00632v1 + arXiv:2010.05525v1
- verdict: **ALIGNED**

| behaviour | passed |
|---|---|
| single_user_cooccurrence_is_not_a_swing_pair | True |
| two_user_score_matches_swing_eq2 | True |
| candidates_are_ranked_by_swing_score | True |
| repeated_user_prefix_is_deduplicated | True |
| swing_scores_match_the_independent_reference | True |
| real_train_sampling_draws_only_scored_pairs | True |
| same_pair_batch_feeds_eq7_and_cvpm | True |
| dual_tower_masks_same_trigger_false_negatives | True |
| dual_tower_gradients_reach_both_sides | True |
| cvpm_mask_matches_same_item_and_bidirectional_positives | True |
| hamr_full_collision_keeps_the_margin_and_gradient | True |
| only_the_swing_pair_source_changed | True |
