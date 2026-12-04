# Mutation tests — issue #288 R01 (the same-anchor final-q ranking loss)

Every mutation is injected into a **copy** of `same_anchor_loss.py`; the copy and the test files run in
a temporary directory (`tests/test_mutation.py`).  A mutation counts as caught only when the run
reports a **failed assertion** (a crash or an import error does not count).

| mutation | the injected error | the catching test |
|---|---|---|
| M1_sign_flip | `d_pos - d_neg + margin` becomes `d_neg - d_pos + margin` | `test_hand_computed_hinge_mean`, `test_inverted_order_and_insufficient_margin` |
| M2_margin_sign | the margin enters with the opposite sign | `test_hand_computed_hinge_mean` |
| M3_wrong_reduction | the mean over the groups becomes a sum | `test_hand_computed_hinge_mean` |
| M4_dropped_level | the final q drops the third level's codeword | `test_a_dropped_level_changes_the_q` |
| M5_swapped_pairs | the positive distance reads the negative item | `test_hand_computed_hinge_mean`, `test_inverted_order_and_insufficient_margin` |
| M6_holdout_leak | the hold-out groups enter the training sampling | `test_the_index_sampling_is_deterministic_and_uses_only_the_training_groups` |
| M7_detached_codebook | the codebook gradient is detached | `test_the_gradient_reaches_all_three_codebooks_and_not_the_encoder` |
| M8_no_margin_validation | the loss accepts a non-positive margin | `test_the_margin_must_be_positive_and_is_frozen` |

The three required classes are covered: **numerical** (M1, M2, M3), **structural** (M4, M5 - the
supervised representation and the pair routing) and **routing/leakage** (M6, M7, M8 - the hold-out
leak, the detached codebook gradient and the margin validation).
