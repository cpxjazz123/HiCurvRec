# LETTER gradient assembly (issue #676)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq` @ `46ef6fdbfa3c8cca4682af9fe54e44f2962ea631`
- before: `d474e19875afd906d4e0595723a3fef28320ed07`
- source digest: `3a06545abffe9843ee54aa5b4b5b9a8576b93de22ff4a3e67a6b0b8099e03ade`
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
| auxiliary_regularisers_run_at_first_and_later_epochs | True |
| gradients_are_base_plus_the_weighted_regularisers | True |
| near_zero_encoder_base_keeps_the_diversity_gradient | True |
| pre_fix_gradient_deviates_from_the_weighted_sum | True |
| hard_code_selection_and_reload_still_hold | True |
