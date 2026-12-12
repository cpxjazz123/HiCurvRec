# Issue #1089 mutations

All five are executable tests in `tests/test_l3residual_mutations.py`; the
53-test candidate suite passes.

| # | mutation | sentinel |
|---|---|---|
| M1 | g=0 still installs L1 | `test_mutation_g0_installs_l1` |
| M2 | g=0 has nonzero residual | `test_mutation_g0_nonzero_residual` |
| M3 | residual used as additive bias | `test_mutation_l3_residual_as_bias` |
| M4 | L1/L2 target changed | `test_mutation_l1_l2_target_changed` |
| M5 | recip calibration/graph mixed in | `test_mutation_recip_inputs` |
