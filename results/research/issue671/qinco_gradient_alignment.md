# Issue #671 QINCo training gradient

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq`
- before commit: `37324044e5d480cbea2df22a267ae7808b1bb304`
- after commit: `ec5d9833315d88069e850d6eebe9131159a85f7a`
- source digest: `a060405ed2639561738a2da6016670add3b36383efc043883e791d5d835d9e71`
- config sha256: `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`
- reference: `arXiv:2401.14732 + facebookresearch/Qinco@5a324954`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue671/qinco_gradient_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| full_training_gradient_matches_the_prefix_reference | 0.000e+00 | 1e-06 | PASS |
| local_codebook_term_has_no_qinco_parameter_gradient | 0.000e+00 | 0e+00 | PASS |
| later_prefix_still_reaches_earlier_levels | 6.184e-01 | 0e+00 | PASS |
| real_config_full_gradient_matches_the_prefix_reference | 0.000e+00 | 1e-06 | PASS |
| encoder_decoder_keep_framework_gradients | 0.000e+00 | 1e-06 | PASS |
| base_first_bias_free_and_reload_still_hold | 1.431e-06 | 8e-06 | PASS |

QINCo codebooks/conditional networks now train only through the prefix reconstruction sum; the local codebook value carries no codeword-side graph.
