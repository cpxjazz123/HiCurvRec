# Mutations (5 required)

| # | mutation | expected | test |
|---|---|---|---|
| 1 | no regularizer (`strength=0`) | exact zero, no graph | `test_uniform_usage_has_zero_gap_and_strength_zero_is_exact` |
| 2 | gradient leaks to encoder/L1/L2 | non-L3 grads exist | `test_stop_gradient_keeps_input_and_non_l3_parameters_clean` + `GRAD_ISOLATION.json` |
| 3 | sign reversal | negative gap for skewed usage | `test_skewed_usage_is_positive` |
| 4 | sum instead of batch mean | duplicate-batch loss doubles | `test_batch_mean_normalization` |
| 5 | target changed | target digest differs | `test_target_identity_is_unchanged` |
| 6 | wrong trigram stats | counts/collision mismatch | `test_stats_known_trigrams` |

All pass; candidate suite **83 passed**.
