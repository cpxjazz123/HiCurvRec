# Issue #522 mutations

| # | mutation | detector |
|---|---|---|
| A | ignore the `valid` mask in `ricci_loss` | `tests/test_hiercurv_mutation.py::test_mutation_a_...` |
| B | collapse the four subspace curvatures to one scalar (group curvature) | `test_mutation_b_...` |
| C | remove `.detach()` on the Ricci anchor input | `test_mutation_c_...` (encoder receives gradient) |
| D | feed the prefix curvature `c12` to the L3 branch (share, no L3 decoupling) | `test_mutation_d_...` |
