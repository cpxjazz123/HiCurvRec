# R3-VAE alignment (group 7)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq` @ `e09962af3b99e7056edde76ebe0d0a4bf7c36e9b`
- source digest: `45abcce227515274ad0e1d7b5c73c80127eaed5bed1fb37b07b5cd7eca5d60a1`
- config sha256: `None`
- reference: arXiv:2604.11440v3
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| reference_projection_matches_the_paper | 0.000e+00 | 1.0e-06 | True |
| rating_is_normalised_dot_softmax | 0.000e+00 | 1.0e-06 | True |
| sid_is_the_argmax_and_cumulative_is_alpha_r_plus_sum | 0.000e+00 | 0.0e+00 | True |
| sc_pd_match_the_equations | 0.000e+00 | 1.0e-06 | True |
| soft_rating_has_no_ste_and_trains_ref_and_codebooks | 0.000e+00 | 0.0e+00 | True |
| init_codebook_is_residual_kmeans | 0.000e+00 | 0.0e+00 | True |
| checkpoint_reload_reproduces_the_sid | 0.000e+00 | 0.0e+00 | True |
