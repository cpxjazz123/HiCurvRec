# Issue #529 mutations

| # | mutation | detector |
|---|---|---|
| A | drop the reference-diameter ratio | `test_diameter_normalisation_is_one_and_blocks_sphere_shrink` |
| B | freeze curvature (`c = 0`) | `test_curvature_moves_distance_in_the_expected_direction`; sign probe |
| C | supervise `q1+q2+q3` again (dual-scale) | `test_motif_supervision_is_prefix_only`; audit prefix-vs-full gap |
| D | build the leaf residual from `quantized - prefix` (two nested STEs) | `test_leaf_dispersion_gradient_only_reaches_the_encoder` |
| E | drop the same-prefix mask or the `relu(cos)` cutoff | `test_leaf_dispersion_bucket_selection_and_scale_invariance` |
| F | omit the readout `all_reduce` / broadcast in DDP | four-rank `scripts/ddp_smoke.py` (`head_diff=0`, `curv_diff=0`) |
