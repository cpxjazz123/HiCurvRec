# Mutation tests — issue #287 round 5 (the same-anchor L1 ranking loss)

Every mutation is injected into a **copy** of `same_anchor_loss.py`; the copy and the test files run
in a temporary directory (`tests/test_mutation.py`).  A mutation counts as caught only when the run
reports a **failed assertion** (a crash or an import error does not count).  The machine-readable
record is `MUTATIONS.json` (written by the test) and the raw outcomes are below.

| mutation | the injected error | the catching test (the named assertion) |
|---|---|---|
| M1_sign_flip | `d_pos - d_neg + margin` becomes `d_neg - d_pos + margin` | `test_hand_computed_hinge_mean`, `test_inverted_order_is_penalised`, `test_insufficient_margin_is_zero` |
| M2_margin_sign | the margin enters with the opposite sign | `test_hand_computed_hinge_mean`, `test_inverted_order_is_penalised`, `test_insufficient_margin_is_zero` |
| M3_wrong_reduction | the mean over the groups becomes a sum | `test_hand_computed_hinge_mean`, `test_reference_consistency_on_random_inputs` |
| M4_wrong_level | the supervised VQ level is off by one | `test_the_supervised_vector_is_the_selected_l1_codeword`, `test_only_the_supervised_level_carries_the_pair_gradient` |
| M5_swapped_pairs | the positive distance reads the negative item | `test_hand_computed_hinge_mean`, `test_inverted_order_is_penalised`, `test_insufficient_margin_is_zero` |
| M6_holdout_leak | the hold-out groups enter the training sampling | `test_the_index_sampling_is_deterministic_and_uses_only_the_training_groups` |
| M7_detached_codebook | the codebook gradient is detached, so the loss cannot train the code geometry | `test_only_the_supervised_level_carries_the_pair_gradient` |
| M8_soft_assignment | the soft assignment replaces the hard selected codeword | `test_the_supervised_vector_is_the_selected_l1_codeword`, `test_only_the_supervised_level_carries_the_pair_gradient` |

The three classes the skill asks for are covered: **numerical** (M1, M2, M3), **structural**
(M4, M5, M8 — a wrong reduction, a wrong routing of the pair and a soft instead of a hard codeword)
and **routing/leakage** (M6, M7 — the hold-out leak and the detached codebook gradient).

The mutation set is unchanged from round 2: round 5 changes only the **frozen index** and the
**frozen margin**, so the loss code, its tests and the mutation set are the same objects.
