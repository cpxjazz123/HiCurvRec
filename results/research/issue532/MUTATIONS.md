# Issue #532 mutations

| # | mutation | detector |
|---|---|---|
| A | drop `phi` (feed raw coordinates) | `test_phi_origin_slope_tiny_and_extreme_values_are_finite`; `test_phi_matches_the_closed_form_on_a_random_vector` |
| B | drop the reference-diameter ratio | `test_diameter_normalisation_is_one_and_blocks_sphere_shrink` |
| C | let the curvature loss touch the head/encoder | `test_curvature_loss_is_isolated_from_the_encoder_and_head` |
| D | let the prefix touch blocks 1–3 | `test_prefix_only_reaches_block_zero` |
| E | change the block-0 0.75/0.25 weights | `test_zero_curvature_alignment_is_the_elementwise_huber` (exact weight sum) |
| F | omit the readout broadcast/all-reduce in DDP | four-rank `scripts/ddp_smoke.py` (`head_diff=0`, `curv_diff=0`) |
