# Issue #533 mutations

| # | mutation | detector |
|---|---|---|
| A | bypass `self.head` and score the raw codes (the #532 defect) | `test_alignment_loss_updates_the_shared_head`; `test_zero_curvature_alignment_is_the_elementwise_huber` (through `graph_coordinate_loss(head.head, ...)`) |
| B | let the prefix update high-band head rows | `test_prefix_only_reaches_block_zero` (`weight.grad[8:] == 0`, `bias.grad[8:] == 0`) |
| C | hardcode the edge audit to c=0 (the #532 audit defect) | `test_edge_geodesic_reports_euclidean_and_curved_lengths` |
| D | drop `phi` (feed raw coordinates) | `test_phi_origin_slope_tiny_and_extreme_values_are_finite` |
| E | drop the reference-diameter ratio | `test_diameter_normalisation_is_one_and_blocks_sphere_shrink` |
| F | let the curvature loss touch the head/encoder | `test_curvature_loss_is_isolated_from_the_encoder_and_head` |
| G | omit the DDP broadcast/all-reduce | four-rank `scripts/ddp_smoke.py` (`HEAD_MOVED=True`, `head_diff=0`, `curv_diff=0`) |
