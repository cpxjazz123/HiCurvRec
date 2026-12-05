# QINCo alignment (group 10)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq` @ `1e4e91c63510166fd6fc5f97bd3cc2eea7309af4`
- source digest: `64878b195094c8bfd598c2d80343c0e496338f21454e9494540d7d27c92a21d6`
- config sha256: `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`
- reference: arXiv:2401.14732 + facebookresearch/Qinco@5a324954
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| conditional_network_is_affine_plus_four_residual_blocks | 0.000e+00 | 0.0e+00 | True |
| candidate_vectors_match_the_implicit_codebook | 0.000e+00 | 1.0e-06 | True |
| level_zero_is_the_base_codebook_identity | 0.000e+00 | 0.0e+00 | True |
| two_segment_encoding_matches_the_paper | 0.000e+00 | 0.0e+00 | True |
| last_level_loss_reaches_the_earlier_prefix | 0.000e+00 | 0.0e+00 | True |
| base_tables_are_the_residual_kmeans_initialiser | 0.000e+00 | 0.0e+00 | True |
| real_path_forward_backward_and_reload | 0.000e+00 | 0.0e+00 | True |
