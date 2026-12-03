# Issue #539 mutations

| # | mutation | detector |
|---|---|---|
| A | freeze `c_dec = 0` (single-ended regression, the #538 defect) | `test_dual_end_to_end_curvatures_do_not_collapse` |
| B | remove the energy rescaling at either end | `test_both_ends_conserve_energy_and_bound_the_radius` |
| C | forget to bind either `saved_curvatures` into the checkpoint | `test_single_batch_and_checkpoint_export_agree` |
| D | pass `cold_curvature=False` in the cold phase | `test_cold_and_zero_curvature_are_exact_linear_projections` |
| E | skip the `bank` all_reduce/broadcast for either group | four-rank smoke `enc_diff/dec_diff = 0` |
| F | tie `c_dec = -c_enc` or hard-code one sign | `test_both_ends_learn_independent_signed_curvature` |
