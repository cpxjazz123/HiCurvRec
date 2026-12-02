# Issue #524 mutations

| # | mutation | detector |
|---|---|---|
| A | bypass the chart in the model forward | `test_mutation_a_bypassing_the_chart_in_forward_is_detected` (chart-space latent changes) |
| B | drop the energy normalisation gamma | `test_mutation_b_dropping_the_energy_normalisation_is_detected` (energy leaves 1.0) |
| C | skip the chart in `get_indices` | `test_mutation_c_skipping_the_chart_in_get_indices_is_detected` (SID differs from the charted path) |
| D | freeze alpha | `test_mutation_d_freezing_alpha_removes_its_gradient` |
