# Issue #1064 mutation record

All checks are in `tests/test_v27_mutations.py`; production files are not modified.

| id | injected error | catching test/assertion |
|---|---|---|
| M1 | disable L3 signal | `test_mutation_no_l3_signal_is_killed`: ON L3 cost must differ from base |
| M2 | gate outside [0,1] or zero | `test_mutation_gate_is_bounded_and_sign_killed` |
| M3 | remove bias normalisation | `test_mutation_normalisation_is_checked`: raw distance is not the normalised bias |
| M4 | replace L1 or L2 while installing L3 | `test_mutation_l1_l2_are_not_replaced` |
| M5 | mutate frozen target digest | `test_mutation_frozen_target_digest_is_bound` |
