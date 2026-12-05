# LETTER regulariser timing (issue #674)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq` @ `d474e19875afd906d4e0595723a3fef28320ed07`
- before: `d8c9eef188fb32eeddbf95bdac7a5c9b30377c42`
- source digest: `e0b46b2c600c569b8f629589cca3bf1ece28f8d2c015d94436a9e27c8484e56a`
- config sha256: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2405.07314v3
- verdict: **ALIGNED**

| behaviour | passed |
|---|---|
| constrained_kmeans_labels_match_the_author_solver | True |
| diversity_loss_matches_the_author_equation | True |
| diversity_gradient_is_codebook_only | True |
| collab_loss_matches_the_author_raw_inner_product | True |
| collab_uses_the_batch_cf_rows | True |
| real_path_updates_encoder_and_codebooks | True |
| auxiliary_regularisers_are_not_epoch_gated | True |
| pre_fix_first_update_had_no_regulariser_gradient | True |
| first_update_carries_the_collaborative_gradient | True |
| first_update_carries_the_diversity_gradient | True |
| hard_code_selection_and_reload_still_hold | True |
| first_update_carries_both_regularisers_together | True |
