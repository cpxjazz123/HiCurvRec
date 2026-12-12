# Issue #1080 mutation sentinels

| # | mutation | killed by |
|---|---|---|
| 1 | L3 loss enabled before epoch 500 | `test_l3_schedule_boundaries`, `test_phase_a_has_no_l3_gradient` |
| 2 | L3 loss never enabled at/after 500 | `test_l3_schedule_boundaries`, `test_phase_b_has_l3_gradient` |
| 3 | L1/L2 target changed | `test_mutation_l1_l2_changed_is_killed` |
| 4 | c=0 residual/digest not Phase-1 | `test_zero_curvature_kernel_is_unit` |
| 5 | negative/non-symmetric kernel | `test_mutation_negative_kernel_is_rejected` |
| 6 | target digest unchanged under changed coords | `test_mutation_target_digest_changed_is_killed` |
| 7 | graph-curvature/V26 fallback enters mechanism or trainer | source-scan tests |
