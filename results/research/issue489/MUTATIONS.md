# Issue #489 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| keep direct edges in the square motif | `C4`-with-chord pair keeps weight 2 | `test_the_square_motif_drops_direct_edges_and_keeps_two_hop_pairs` |
| drop the `C >= 2` restriction | pure 5-ring gains motif edges | `test_a_pure_five_ring_has_neither_motif` |
| drop the top-50 trim | the real target's pair count/hash changes | `test_the_real_target_is_hash_bound_and_recomputable` (sha/digest) |
| skip the max-symmetrisation | the motif stops being symmetric and the digest changes | target digest + sha check |
| read the L2 head from `q1` only | recomputed level vector disagrees with the module output | `test_the_level_vectors_agree_with_the_public_cumulative_vector` |
| standardize the square target over all rows | masked rows stop being zero | `HierTarget` row check |
| swap the heads (L1 head reads `q1+q2`) | audit loss/route test mismatch | `test_both_heads_backpropagate_into_the_encoder` + wiring |
