# Issue #1060 mutation record

All mutations are applied in-process by `tests/test_v25_mutations.py`; production
files are not modified.

| id | injected error | catching test/assertion |
|---|---|---|
| M1 | every edge treated as local (`K=1` everywhere) | `test_mutation_all_edges_local_collapses_the_target`: ON build must fail, because the target digest would not change from the identity build |
| M2 | no local edges (all edges long-range) | `test_mutation_no_local_edges_breaks_the_l1_preservation`: `local.sum()==0` violates the required local class |
| M3 | zero/negative kernel values | `test_mutation_zero_kernel_is_rejected`: `weighted_adjacency` raises `ValueError` before returning a target |
| M4 | sum kernel instead of product kernel | `test_mutation_sum_kernel_disagrees_with_the_independent_reference`: long-range weights diverge from `reference.py` |
| M5 | ascending instead of descending top-k | `test_mutation_ascending_local_order_flips_the_partition`: `(0,1)` leaves the local set and `(0,2)` enters it |

All five are caught by the specified invariant tests; none relies on an import
error or a bare crash.
