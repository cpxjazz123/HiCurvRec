# QuaSID alignment (group 3)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` @ `1f00a92179460c9a14b2eed09afdd9e89e8360bc`
- source digest: `a574ca5e65346efbd1628d72c9145eccf79c5c139c6d46025beff6eaca0aba0d`
- config sha256: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2603.00632v1
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| dual_tower_masks_same_trigger_false_negatives | 0.000e+00 | 1.0e-06 | True |
| dual_tower_gradients_reach_both_sides | 0.000e+00 | 0.0e+00 | True |
| cvpm_mask_matches_paper_mask_product | 0.000e+00 | 1.0e-06 | True |
| hamr_loss_matches_paper_hinges | 0.000e+00 | 1.0e-06 | True |
| hamr_full_collision_is_the_stronger_penalty | 0.000e+00 | 0.0e+00 | True |
| real_pair_batch_loss_and_gradients | 0.000e+00 | 0.0e+00 | True |

## Constants

- paper offline: {'R': 1, 'm_full': 0.8, 'm_partial': 0.5, 'lambda_cl_tuned_peak': 0.1, 'lambda_full_range': [0.05, 0.8], 'lambda_partial_range': [0.01, 0.8], 'lambda_full_best': 0.2, 'lambda_partial_best': 0.1}
- candidate: {'R': 1, 'm_full': 0.5, 'm_partial': 0.3, 'lambda_cl': 0.1, 'lambda_full': 1.0, 'lambda_partial': 0.5, 'temperature': 0.1}
- weights and margins are frozen experiment constants (no retuning under the one-run policy); only the structural mask in L_cl was changed by issue #657
