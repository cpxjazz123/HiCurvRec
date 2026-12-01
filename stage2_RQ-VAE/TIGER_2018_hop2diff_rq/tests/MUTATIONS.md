# Issue #369 MUTATIONS.md

All mutations are injected in `tests/test_mutation.py`; each test asserts that the same check guarding the production
path rejects the mutation. A crash or import error is not accepted as detection.

| # | Mutation | Type | Caught by (explicit assertion) | Test |
|---|---|---|---|---|
| M1 | `softmax(-d/T)` → `softmax(+d/T)` (sign flip) | numeric | `q[0,1] == 0.9820137900379085` | `test_mutation_softmax_sign_is_caught` |
| M2 | keep the anchor in its own support | structural | support of anchor 0 equals `[1,2]`, not `[1,0,2]` | `test_mutation_keeping_anchor_is_caught` |
| M3 | skip the post-truncation renormalisation | structural | row sum equals `1.0` | `test_mutation_missing_renormalisation_is_caught` |
| M4 | tie-break descending `item_id` | routing/identity | support of anchor 1 equals `[0,2]` | `test_mutation_descending_tie_break_is_caught` |
| M5 | `KL(p||q)` → `KL(q||p)` | numeric | value equals `KL(target||model)` | `test_mutation_reversed_kl_is_caught` |
| M6 | drop the denominator clamp | numeric/degenerate | production loss is finite; mutation produces NaN | `test_mutation_missing_denominator_guard_is_caught` |
| M7 | second-order coefficient `0.5` → `0.25` | numeric | anchor 0 target equals `[0.8,0.2]` | `test_mutation_second_order_coefficient_is_caught` |

Coverage: numeric coefficients/signs (M1, M5, M7), structure/masking/normalisation (M2, M3, M6), identity routing
(M4). The production table is re-checked against the unmutated assertions in
`test_production_table_withstands_all_mutations`.
