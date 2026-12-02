# Issue #522 mutations

Issue-specified four (all implemented in `tests/test_hiercurv_spec.py` and
`tests/test_hiercurv_isolation.py`):

| # | mutation | detector |
|---|---|---|
| A | freeze the curvature field to exactly zero (drop all curvature) | `test_mutation_a_freezing_the_field_changes_the_readout` |
| B | remove `quantized.detach()` from the Ricci anchor | `test_mutation_c_detaching_errors_are_visible`, `test_ricci_loss_updates_the_field_but_not_the_encoder` |
| C | merge `q3` back into the prefix (`z12 += q3`, L3 branch zeroed) | `test_mutation_c_merging_q3_into_the_prefix_changes_the_readout` |
| D | drop the Forman-Ricci triangle term `3*tri_G(u,v)` | `test_mutation_d_missing_triangle_term_changes_the_ricci_target` |

Additional coverage kept:

| # | mutation | detector |
|---|---|---|
| E | ignore the `valid` mask in the Ricci loss | `test_mutation_a_ignoring_the_valid_mask_changes_the_anchor` |
| F | collapse the four subspace curvatures to one scalar | `test_mutation_b_group_curvature_changes_the_layer_output` |
| G | share `c12` with the L3 branch (no L3 decoupling) | `test_mutation_d_sharing_the_prefix_curvature_for_l3_changes_output` |
