# Issue #501 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| return `B` (unit weights) instead of the open-wedge weight | cube edges weigh 1 instead of 4 | `test_a_triangle_free_cubic_graph_keeps_every_edge_at_weight_four` |
| drop the `− 2 t_uv` triangle correction | `K_4` edges gain weight | `test_a_complete_clique_has_no_open_wedge` |
| add virtual non-adjacent entries | `nnz` exceeds the real-edge count | `test_the_real_target_is_hash_bound_and_masks_nine_nodes` (`wedge_edges == 115364`, share `1.0`) |
| mask on in-degree only / skip the diagonal reset | mask count or digest changes | real-target digest check |
| point at the reciprocal target | sha256 mismatch | target sha check in `train_rqvae` |

Executed on the real tree (log: `mutation_a.txt`, `mutation_b.txt`):

- unit weights (`a = b.copy()`): **3 failed**, incl. the cube weight-4 test.
- no triangle correction (`d_u + d_v - 2`, dropping `-2 t_uv`): **2 failed**, incl.
  the `K_4` zero test.
