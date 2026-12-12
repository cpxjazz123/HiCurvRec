# Issue #1088 mutations

All five are executable tests in `tests/test_v2_mutations.py`; the 57-test
candidate suite passes.

| # | mutation | sentinel |
|---|---|---|
| M1 | g=0 still installs the L1 wrapper | `test_mutation_g0_installs_l1_is_killed` |
| M2 | g=0 still installs the L3 bias | `test_mutation_g0_installs_l3_is_killed` |
| M3 | L3 bias runs without the gate | `test_mutation_l3_without_gate_is_killed` |
| M4 | L1/L2 target changed | `test_mutation_l1_l2_target_changed_is_killed` |
| M5 | recip calibration/graph mixed in | `test_mutation_recip_calibration_or_graph_is_killed` |
