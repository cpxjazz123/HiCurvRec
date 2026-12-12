# Issue #1084 mutation sentinels

| # | mutation | killed by |
|---|---|---|
| 1 | g=0 still installs v26 L1 | `test_l1_prior_is_not_installed_when_gate_zero` |
| 2 | g=0 still installs L3 bias | `test_l3_bias_is_gated_and_only_layer2` |
| 3 | L3 bias bypasses the gate | `test_l3_bias_is_gated_and_only_layer2`, gate test |
| 4 | L1/L2 target changed | real `np.array_equal` test |
| 5 | L3 bias written into inference/export/state | `state_dict_has_l3_context` assertion, export smoke |
| 6 | negative/non-symmetric K_geo | `test_mutation_negative_kernel_is_rejected` |
| 7 | graph-curvature/V26 fallback source | source-scan tests |
