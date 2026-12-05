# LETTER alignment (issue #656)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq` @ `cb35e1ea20cc4f593b9166936529a7e6d8ab0afd`
- source digest: `e5bdd6e5cbbeba6053658163eb7d5a22b160a0b08653d169cb20eea058d5e2ed`
- config sha256: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2405.07314v3
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| constrained_kmeans_labels_match_the_author_solver | 0.000e+00 | 0.0e+00 | True |
| diversity_loss_matches_the_author_equation | 0.000e+00 | 1.0e-06 | True |
| diversity_gradient_is_codebook_only | 0.000e+00 | 0.0e+00 | True |
| collab_loss_matches_the_author_raw_inner_product | 0.000e+00 | 1.0e-06 | True |
| collab_uses_the_batch_cf_rows | 0.000e+00 | 1.0e-05 | True |
| real_path_updates_encoder_and_codebooks | 0.000e+00 | 0.0e+00 | True |
