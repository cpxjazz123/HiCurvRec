# Issue #344 — mutation record

| id | mutation | catching assertion |
|---|---|---|
| M1 | the target distribution's normalizer dropped | `test_transition_soft.py::test_target_distribution_sums_to_one_and_retains_mass` (sum ≠ 1) / `test_transition_mutation.py::test_normalizer_mutant_is_caught_by_the_sum` |
| M2 | the head's projections made symmetric (W_s = W_t) | `test_transition_soft.py::test_head_is_asymmetric` / `test_symmetric_head_mutant_is_caught_by_asymmetry` |
| M3 | the smoothing removed (alpha = 0) | `test_target_distribution_sums_to_one_and_retains_mass` (the smoothing share > 0) / `test_smoothing_removal_mutant_is_caught_by_the_share` |
| M4 | the CE sign flipped | `test_transition_mutation.py::test_sign_mutant_changes_the_loss` |
| M5 | the loss collapsed to the first level only | `test_level_collapse_mutant_changes_the_loss` |
| M6 | the gradient routing silently switched (the soft loss expected to reach the codebook) | `test_loss_gradients_reach_encoder_and_codebook_not_decoder` (the actual paths: the encoder and the head receive gradients; the codebook does not from this proxy; the native quantisation loss does) |
