# Issue #1082 mutation sentinels

| # | mutation | killed by |
|---|---|---|
| 1 | g=0 still installs v26 L1 | `test_l1_prior_is_not_installed_when_gate_zero`, gate tests |
| 2 | g=0 still has nonzero L3 residual | g0/c0 target tests |
| 3 | L1 prior ignores gate | `test_l1_prior_is_not_installed_when_gate_zero` |
| 4 | L3 residual fabricated at c=0 | zero-curvature target test |
| 5 | L1/L2 target changed | real `np.array_equal` test |
| 6 | K_geo negative/non-symmetric | `test_mutation_negative_kernel_is_rejected`, kernel identity |
| 7 | source drops gate wiring | `test_v35_gate_wiring` |
