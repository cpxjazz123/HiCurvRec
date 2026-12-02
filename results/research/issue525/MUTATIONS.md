# Issue #525 mutations

| # | mutation | detector |
|---|---|---|
| A | `apply_radial` omits the fixed-point radius (the #524 defect) | `test_bug1_mutation_missing_radius_breaks_energy` (energy leaves 1±0.02 at non-unit scale) |
| B | drop the gamma normalisation | `test_mutation_b_dropping_the_energy_normalisation_is_detected` |
| C | skip the chart in `get_indices` | `test_mutation_c_skipping_the_chart_in_get_indices_is_detected` |
| D | freeze alpha | `test_mutation_d_freezing_alpha_removes_its_gradient` |
