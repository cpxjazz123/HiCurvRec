# Mutations

| # | mutation | expected | test |
|---|---|---|---|
| 1 | no prior / lower new support | reject prior | `test_prior_rejects_when_new_support_is_lower` |
| 2 | equal/higher new support | accept | `test_prior_accepts_equal_or_higher_support` |
| 3 | collision budget zero | accept 0 | `test_mutation_zero_budget_rejects_every_switch` |
| 4 | L1/L2 changed | fail equality | `test_g0_is_bitwise_and_l1_l2_unchanged` / real run |
| 5 | non-determinism | different fingerprints | `test_prior_stats_and_determinism` |
| 6 | target/prior changed | digest mismatch | `START_HASHES.json` + `DUPLICATE_CHECK.json` |

All pass: **82 passed**.
