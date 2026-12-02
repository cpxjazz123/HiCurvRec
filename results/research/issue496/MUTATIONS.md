# Issue #496 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| fuse before normalization | `K4`/`C4` weight checks fail | `test_k4_keeps_only_the_triangle_term_at_weight_0_7` / `test_a_pure_four_ring_keeps_only_the_square_term_at_weight_0_3` |
| swap the 0.7/0.3 weights | `S_comb` no longer equals `0.7 S_tri` / `0.3 S_sq` | same two tests |
| mask only on the triangle degree | 4-ring-only nodes lose coordinates | `test_a_pure_four_ring_keeps_only_the_square_term_at_weight_0_3` + target mask |
| keep the triangle mask as the only mask | #495-complement nodes drop | `test_the_real_target_is_hash_bound_and_masks_the_union_complement` |
| drop the `S + 0.5 S²` propagation | the target digest changes | target sha256/digest check |
| standardize over all rows | masked rows stop being zero | `GraphTarget` row check |
| use the single-triangle target | sha256 mismatch | target sha check in `train_rqvae` |
