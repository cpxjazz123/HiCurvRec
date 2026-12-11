# Mutations (5 required)

| # | mutation | expected | test |
|---|---|---|---|
| 1 | no regularizer (`strength=0`) | exact zero, no graph | `test_usage_loss_is_zero_at_uniform_and_strength_zero` |
| 2 | gradient leaks to encoder/L1/L2 | non-L3 grads exist | `test_stop_gradient_keeps_input_and_other_parameters_clean` + actual `GRAD_ISOLATION.json` |
| 3 | sign reversal | negative loss for skewed usage | `test_usage_loss_is_positive_for_skewed_usage` |
| 4 | sum instead of batch mean | duplicate-batch loss doubles | `test_usage_loss_normalization_is_batch_mean_not_sum` |
| 5 | target changed | target digest differs | `test_target_identity_is_unchanged` |
| 6 | wrong usage statistics | counts/collision mismatch | `test_usage_stats_known_counts_and_collision` |

All pass; full candidate suite **83 passed**.
