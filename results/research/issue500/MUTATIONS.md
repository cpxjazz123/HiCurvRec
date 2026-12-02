# Issue #500 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| use the undirected union instead of the intersection | single-direction pairs survive | `test_a_single_directed_path_and_a_three_cycle_have_no_reciprocal_edges` |
| keep `B` instead of `B ⊙ Bᵀ` | the directed 3-cycle gains edges | same test |
| skip the diagonal reset | self loops appear and the digest changes | target digest |
| mask on the out-degree only | the mask count changes | `test_the_real_target_is_hash_bound_and_masks_7870_nodes` |
| use the single FFL target | sha256 mismatch | target sha check in `train_rqvae` |
