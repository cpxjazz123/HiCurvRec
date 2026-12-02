# Issue #495 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| keep direct edges in the motif | the chorded 4-ring keeps weight 2 | `test_direct_edges_never_survive_even_with_two_common_neighbours` |
| drop the `C >= 2` restriction | a pure 5-ring gains motif edges | `test_a_pure_five_ring_has_no_four_ring_motif` |
| skip the top-50 trim | sparse and brute-force references disagree on a row | `test_the_sparse_motif_agrees_with_the_brute_force_reference` |
| skip the max-symmetrisation | the motif is asymmetric and the digest changes | reference test + target digest |
| standardize over all rows | masked rows stop being zero / mu, sd drift | `test_the_real_target_is_hash_bound_and_masks_167_nodes` |
| swap the target for the triangle one | sha256/digest mismatch | target sha check in `train_rqvae` |
| drop `return_quantized` readout | gradient test fails | `test_the_coordinate_gradient_reaches_the_encoder` |
