# Issue #528 mutations

| # | mutation | detector |
|---|---|---|
| A | drop the reference-diameter ratio (`d~ = d_c`) | `test_diameter_normalisation_is_one_and_blocks_sphere_shrink` (normalised reference RMS must stay at `D(0)`) |
| B | freeze curvature (`c = 0`) | `test_curvature_moves_distance_in_the_expected_direction`; sign probe |
| C | drop the prefix branch (`PREFIX_WEIGHT = 0`) | `test_prefix_branch_reaches_the_low_codebooks`; wiring test |
| D | omit the readout `all_reduce` / broadcast in DDP | four-rank `scripts/ddp_smoke.py` (`head_diff=0`, `curv_diff=0`) |
| E | move geometry back into the encoder/quantizer | `test_return_parts_is_bit_identical_to_the_default_path` + provenance diff (model/layers.py numeric path) |
