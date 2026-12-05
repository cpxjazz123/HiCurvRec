# GRIT alignment (group 8)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq` @ `ed062526a4a374d9261d5ed483fa6c5f40563ce8`
- source digest: `89c5a5b0ff168e8c1321873bcc1739d25134d22157a5c414638decd8e45fefc9`
- config sha256: `89025595906aa434821729af0da39e155bbdaa17894ed1500bb43d71cc0c1daf`
- reference: arXiv:2602.01140
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| radius_surrogate_matches_eq2 | 0.000e+00 | 1.0e-06 | True |
| transform_is_row_normalised_low_rank_mew | 0.000e+00 | 1.0e-06 | True |
| spectral_clip_bounds_effective_w | 0.000e+00 | 2.0e-05 | True |
| integrated_transform_couples_codeword_gradients | 0.000e+00 | 0.0e+00 | True |
| hard_forward_is_the_transformed_argmin | 0.000e+00 | 0.0e+00 | True |
| real_path_forward_backward_and_reload | 0.000e+00 | 0.0e+00 | True |
