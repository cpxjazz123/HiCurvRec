# Issue #668 QINCo base-codeword order

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq`
- before commit: `1e4e91c63510166fd6fc5f97bd3cc2eea7309af4`
- after commit: `a230045e752afc55dcecb6d16deaa80af3668319`
- source digest: `e571113b5e195048726a098cb37c52ef0de428cdca21f386c57171b440df20cc`
- config sha256: `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`
- reference: `arXiv:2401.14732 + facebookresearch/Qinco@5a324954`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue668/qinco_order_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| candidate_vectors_match_the_author_base_first_order | 7.153e-07 | 1e-06 | PASS |
| old_base_last_order_deviated_from_the_author | 1.695e+00 | 1e-06 | PASS |
| real_stack_selection_matches_the_author_order | 0.000e+00 | 0e+00 | PASS |
| real_stack_cumulative_reconstruction_matches_the_author_order | 1.073e-06 | 4e-06 | PASS |
| selected_candidate_gradient_matches_the_author_order | 0.000e+00 | 1e-06 | PASS |
| first_level_is_the_base_codebook_identity | 0.000e+00 | 0e+00 | PASS |
| checkpoint_reload_reproduces_the_sid | 0.000e+00 | 0e+00 | PASS |
| prefix_gradients_still_reach_earlier_conditional_layers | 0.000e+00 | 0e+00 | PASS |

The fixed step is `h = c + P; h = block(h)` (base-first), not
`c + blocks(P)`.
