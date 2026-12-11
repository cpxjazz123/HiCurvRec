# Mutations (5 required)

| # | mutation | expected | test |
|---|---|---|---|
| 1 | no residual (`gain=0`) | zero/digest Phase 1 | `test_gain_zero_is_bitwise_phase1` |
| 2 | L1/L2 target changed | bitwise check fails | `test_target_file_digest_is_unchanged` + `l1_l2_bitwise_phase1` |
| 3 | target digest unchanged under ON | digest equality | `test_residual_matrix_is_symmetric_bounded_zero_diagonal` |
| 4 | sign reversal | direction check fails | `test_residual_direction_matches_matrix_application` |
| 5 | non-determinism | different arrays/digest | `test_deterministic_and_target_digest_changes` |
| 6 | L3 gradient zero | no codebook grad | `test_l3_loss_gradient_is_nonzero_and_l1_l2_free` |

All pass: **82 passed**.
