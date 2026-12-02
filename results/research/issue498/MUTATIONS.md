# Issue #498 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| use the undirected graph instead of the forward graph | FFL counts/coverage change and the target hash fails | target sha/digest |
| drop the `⊙ B` factor | non-edges survive and the directed 3-cycle test fails | `test_a_directed_three_cycle_has_no_ffl_motif` |
| keep only `B ⊙ B²` (shortcut term) | the path-edge counts vanish and `w.sum()` drops | `test_a_transitive_triangle_keeps_every_edge_at_weight_one` |
| skip the symmetrisation | edges become one-directional and the digest fails | target digest + triangle test |
| treat the 3-cycle as transitive | `A_FFL` nonzero on the cycle | `test_a_directed_three_cycle_has_no_ffl_motif` |
| mask on the out-degree only | validation mask count changes | `test_the_real_target_is_hash_bound_and_masks_2490_nodes` |
