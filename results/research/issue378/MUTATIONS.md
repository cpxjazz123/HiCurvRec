# Issue #378 mutation record

Each mutation is injected into a local variant of one frozen rule. Detection is an
explicit assertion in `tests/test_graphcoord_mutation.py`; a crash or import error is not
counted as detection.

| id | injected defect | caught by | result |
|---|---|---|---|
| M1 | `G = S + 1.0*S^2` (wrong second-order coefficient) | `test_second_order_coefficient_mutation` asserts `G_02 == 0.1767766952966369` | caught |
| M2 | keep the diagonal of `G` | `test_diagonal_removal_mutation` asserts `diag(G) == 0` | caught |
| M3 | standardise isolated rows too | `test_isolated_row_standardization_mutation` asserts isolated coordinate `== 0` | caught |
| M4 | feed the continuous encoder output instead of the hard quantized vector | `test_continuous_bypass_mutation` asserts `quantized != encoder(x)` | caught |
| M5 | average the Huber loss over isolated rows | `test_loss_including_isolated_rows_mutation` asserts an isolated-only loss is exactly zero | caught |
| M6 | drop the deterministic sign rule | `test_sign_rule_mutation` asserts the max-|entry| of each column is positive | caught |
| M7 | ignore the auxiliary weight | `test_zero_weight_mutation` asserts weight 0 gives exactly zero | caught |

The production path is checked separately by 29 passing tests:
`python3.9 -m pytest tests -q` -> 29 passed.
