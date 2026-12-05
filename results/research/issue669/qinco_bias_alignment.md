# Issue #669 QINCo residual-MLP biases

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq`
- before commit: `a230045e752afc55dcecb6d16deaa80af3668319`
- after commit: `d5b48392f9d58568808f839cbfa9d2b1251be045`
- source digest: `3c2650e5dcb20b828c096f6f1cd82eff04f0cd57ab7bf82e8d3e9f2a3a7c38af`
- config sha256: `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`
- reference: `arXiv:2401.14732 + facebookresearch/Qinco@5a324954`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue669/qinco_bias_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| residual_mlp_linears_are_bias_free | 0.000e+00 | 0e+00 | PASS |
| projection_keeps_its_bias | 0.000e+00 | 0e+00 | PASS |
| old_output_bias_witness_deviates_from_the_author | 1.509e+00 | 1e-06 | PASS |
| candidate_block_matches_the_author_block | 0.000e+00 | 1e-06 | PASS |
| conditional_network_values_match_the_author | 4.768e-07 | 1e-06 | PASS |
| conditional_network_vjp_matches_the_author | 0.000e+00 | 1e-06 | PASS |
| real_stack_selection_matches_the_author | 0.000e+00 | 0e+00 | PASS |
| real_stack_cumulative_reconstruction_matches_the_author | 7.153e-07 | 4e-06 | PASS |
| first_level_is_the_base_codebook_identity | 0.000e+00 | 0e+00 | PASS |
| checkpoint_reload_reproduces_the_sid | 0.000e+00 | 0e+00 | PASS |
| prefix_gradients_still_reach_earlier_conditional_layers | 0.000e+00 | 0e+00 | PASS |

The fixed block is `x + Linear(h, d, bias=False)(ReLU(Linear(d, h, bias=False)x))`; only the projection keeps a bias.
