# Issue #670 QINCo codebook initialization

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq`
- before commit: `d5b48392f9d58568808f839cbfa9d2b1251be045`
- after commit: `37324044e5d480cbea2df22a267ae7808b1bb304`
- source digest: `0ac57ff33ab17aedb450549a9e6481d024a6a9ff22733271168d23d155e42284`
- config sha256: `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`
- reference: `arXiv:2401.14732 + facebookresearch/Qinco@5a324954`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue670/qinco_init_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| init_matches_traditional_residual_kmeans | 0.000e+00 | 1e-06 | PASS |
| old_init_depended_on_the_conditional_network | 3.219e+00 | 1e-06 | PASS |
| init_is_independent_of_the_conditional_network_weights | 0.000e+00 | 1e-06 | PASS |
| real_entry_writes_the_traditional_tables | 0.000e+00 | 1e-06 | PASS |
| real_entry_init_does_not_call_candidate_vectors | 0.000e+00 | 0e+00 | PASS |
| base_first_order_and_bias_free_blocks_still_hold | 7.153e-07 | 1e-06 | PASS |
| post_init_forward_reload_and_prefix_gradients | 0.000e+00 | 0e+00 | PASS |

The fixed init fits each level's raw base table, selects the nearest raw codeword and subtracts it; the conditional network is not used.
