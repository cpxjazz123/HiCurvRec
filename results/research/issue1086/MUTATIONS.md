# Issue #1086 mutations

All five are executable tests in `tests/test_v1_mutations.py`; the candidate
suite (57 tests) passes.

| # | mutation | sentinel |
|---|---|---|
| M1 | g=0 still installs the L1 wrapper | `test_mutation_g0_installs_l1_is_killed` |
| M2 | g=0 still installs the L3 bias | `test_mutation_g0_installs_l3_is_killed` |
| M3 | L3 bias runs without `set_batch_ids` gate | `test_mutation_l3_without_gate_is_killed` |
| M4 | L1/L2 target changed instead of Phase 1 | `test_mutation_l1_l2_target_changed_is_killed` |
| M5 | recip calibration/graph mixed into m4 | `test_mutation_recip_calibration_or_graph_is_killed` |
