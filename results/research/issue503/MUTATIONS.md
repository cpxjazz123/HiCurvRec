# Issue #503 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| mix the raw `A` before per-motif degree normalisation | wedge scale swamps the triangle operator | dumbbell comparison `s != 0.5 s_tri` / `s != 0.5 s_wed` |
| drop the triangle term (weight 0) | `K_4` yields zero instead of `0.5 S_tri` | `test_a_complete_clique_is_carried_by_the_triangle_operator_only` |
| drop the wedge term (weight 0) | cube `Q_3` yields zero instead of `0.5 S_wedge` | `test_a_triangle_free_cubic_graph_is_carried_by_the_wedge_operator_only` |
| add virtual non-adjacent entries | union edge count exceeds the real-edge count | real-target test (`union_edges == 115364`, share `1.0`) |
| point at the wedge-only target | sha256 mismatch | target sha check in `train_rqvae` |

Executed on the real tree (logs `mutation_a.txt`, `mutation_b.txt`):

- triangle weight 0: **1 failed** (clique no longer equals `0.5 S_tri`).
- wedge weight 0: **1 failed** (cube no longer equals `0.5 S_wedge`).
