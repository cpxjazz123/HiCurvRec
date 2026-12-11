# Issue #1062 mutation record

All mutations are in-process property checks in
`tests/test_v26_mutations.py`; production code is not modified.

| id | injected error | catching test/assertion |
|---|---|---|
| M1 | disable the L1 signal (strength 0) | `test_mutation_no_signal_is_killed`: ON cost must differ from base |
| M2 | invert the bias sign | `test_mutation_sign_inversion_is_killed` + all bias entries are non-positive |
| M3 | make every edge local (no long-range) | `test_mutation_all_local_is_killed`: long count must be > 0 |
| M4 | remove bias normalisation | `test_mutation_wrong_normalisation_changes_bias`: raw distance is not the normalised bias |
| M5 | mutate the frozen target digest | `test_mutation_target_digest_is_bound`: identity binding changes |

No mutation changes the production files; the test process only constructs
alternative tensors/identities.
