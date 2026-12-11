# Issue #1066 mutation record

| id | injected error | catching check |
|---|---|---|
| M1 | disable calibration | `test_mutation_no_calibration_is_killed`: switched must be >0 |
| M2 | rewrite L1/L2 | `test_mutation_l1_l2_rewrite_is_killed` |
| M3 | non-deterministic selection | `test_mutation_non_deterministic_is_killed` |
| M4 | strength ignored / g=0 not exact | `test_mutation_strength_zero_is_bitwise` |
| M5 | frozen target changed | `test_mutation_target_digest_is_bound` |
