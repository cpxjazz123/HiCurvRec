# Issue #1091 mutations

| # | mutation | sentinel |
|---|---|---|
| M1 | g=0 still installs L1 | `test_mutation_g0_installs_l1...` |
| M2 | g=0 still installs L3 bias | `test_mutation_g0_installs_l3...` |
| M3 | L1 strength not lowered to 0.05 | trainer/source assertions |
| M4 | L1/L2 target changed | `test_mutation_l1_l2_changed...` |
| M5 | recip inputs mixed with m4 | `test_mutation_recip...` |

The v36 mutation file is retained and executed by the candidate suite.
