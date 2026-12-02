# Issue #488 mutations

Each mutation is a plausible implementation error in the *mechanism*; the listed
assertion is the one that must catch it (a crash or an import error does not
count as a catch).

| mutation | expected detection | catching assertion |
|---|---|---|
| drop the motif filter and use `A^2` as the adjacency | a 4-ring gets non-zero motif edges | `test_removing_the_triangle_filter_is_caught_by_the_four_ring_control` / `test_a_pure_four_ring_has_no_triangle_edges` |
| drop the `⊙ A` factor so 2-hop non-edges survive | a path's endpoints get a motif edge | `test_dropping_the_adjacency_factor_is_caught_by_the_weight_of_a_non_edge` |
| use `D^{-1}` instead of `D^{-1/2}` in the motif normalization | sparse and brute-force references disagree | `test_the_sparse_motif_matrix_agrees_with_a_brute_force_reference` (degree matrix) |
| replace `S + 0.5 S^2` with `S + S^2` | recomputed coordinates disagree with the target's `musd` rows | `test_the_real_target_is_hash_bound_and_masks_motif_less_nodes` + row recompute in `graphcoord.GraphTarget` |
| standardize over all rows (including masked) | masked rows stop being zero / `mu,sd` drift from valid rows | `test_standardising_before_masking_is_caught_by_the_zero_rows` |
| swap the sign rule (largest-magnitude entry negative) | the frozen target digest no longer matches | `test_the_real_target_is_hash_bound_and_masks_motif_less_nodes` (digest/hash) |
| use `q1` only instead of the cumulative STE vector | the encoder still gets gradient, but the readout target dim check fails at load | `train_rqvae` target rank/seed check + `test_the_coordinate_gradient_reaches_the_encoder_and_the_cumulative_vector` |
