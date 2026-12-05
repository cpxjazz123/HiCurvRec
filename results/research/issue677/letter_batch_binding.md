# LETTER per-batch regularisers (issue #677)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq` @ `0f15a6b132d890ce6c62005133274e704be55b4a`
- before: `a1e0ddfc4ff157d7b74c2e6e128ece94b0b908b6`
- source digest: `bc852651fed991e2885e3d91fa832c7c39a232b9b328369cee35e7efd5c0d1d3`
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
| each_micro_batch_uses_its_own_ids_and_quantisation | True |
| diversity_uses_this_forward_selected_codewords | True |
| single_backward_equals_base_plus_the_batch_terms | True |
| regularisers_run_at_first_and_later_epochs | True |
| pre_fix_regulariser_batch_was_not_the_training_batch | True |
| hard_code_selection_and_reload_still_hold | True |
| real_entry_one_epoch_smoke | True |
