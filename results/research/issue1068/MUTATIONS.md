# Mutations (5 required)

| # | mutation | expected | test |
|---|---|---|---|
| 1 | unconstrained budget (`collision_budget=1.0`, cap off) | accepts all 264; v28 harmed | `test_mutation_unconstrained_accepts_all_264` |
| 2 | zero collision budget | accepts 0; collision preserved | `test_mutation_zero_budget_rejects_every_switch` |
| 3 | trigram cap removed | a new overfull trigram is accepted | `test_mutation_cap_rejects_a_new_overfull_trigram` (cap on rejects) |
| 4 | L1/L2 changed | first two columns differ | `test_g0_is_bitwise_and_l1_l2_unchanged` |
| 5 | target universe changed / bad size | fail closed | `test_mutation_target_size_mismatch_fails_closed` |
| 6 | non-determinism | two runs differ | `test_deterministic_and_v28_switch_count_reproducible` |

All six pass alongside the inherited 85 tests: **92 passed**.
