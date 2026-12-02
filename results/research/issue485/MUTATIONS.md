# Issue #485 mutations

| mutation | expected | test |
|---|---|---|
| remove one edge from a pure 4-cycle | `C4` of node 0 `1.0 -> 0.0` | `tests/test_graphsq.py::test_a_single_edge_mutation_is_caught_by_c4` |
| replace 4-cycle by 5-cycle at equal degree | `C4` `1.0 -> 0.0` | `test_a_pure_four_ring_is_one_and_a_pure_five_ring_is_zero` |
| use full-graph common neighbours instead of the neighbour-only intersection | reference and vectorised values disagree | `test_vectorised_and_reference_definitions_agree` |
| remove L1 detach from the L2 dual | L1 codebook receives gradient (must be zero) | `test_l2_dual_forward_and_gradient_routes` |
| remove the L2 codebook row from the dual | L2 codebook gradient is zero | `test_l2_dual_forward_and_gradient_routes` |
