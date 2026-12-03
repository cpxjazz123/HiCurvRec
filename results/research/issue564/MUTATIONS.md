# Issue #564 mutations and dedicated tests

| mutation | test | expected result |
|---|---|---|
| set warmup epoch 0 / 50 / 100 / 1000 | `test_warmup_schedule_and_calibrated_curvature` | scale `0 / 0.5 / 1 / 1`; effective `c=0 / 0.5c* / c* / c*` |
| make calibrated curvature a trainable parameter | `test_calibrated_curvature_is_frozen_and_not_a_parameter` | no `alpha`/`curvature` parameter in `named_parameters()` or `state_dict()` |
| set effective curvature to zero | `test_zero_curvature_matches_euclidean_quantizer`, `test_zero_curvature_distance_and_residual_identities` | token equality and `<1e-6` tensor equality with the #501 Euclidean path |
| change one calibrated block curvature | `test_curvature_mutation_changes_distance` | output distance changes |
| detach the calibration curvature | `test_calibration_curvature_gradient_is_nonzero` | `torch.autograd.gradcheck` succeeds; the calibration stage keeps a nonzero gradient |
| same degree, different topology | `test_same_degree_topology_changes_calibrated_curvature` | `curvdiff.build_arrays` returns different `c*` for two 3-regular graphs |
| inject a code into every block | full suite | no NaN/Inf; zero-curvature fallback remains exact |
| duplicate the graphcoord/wedge source | `PROVENANCE.json` | `graphcoord.py`, `graphwedge.py`, `graphcoord_reference.py` byte-identical to `#501` |

The mechanism-specific mutation tests are in
`stage2_RQ-VAE/TIGER_2018_graphwedge_geoquant_rq/tests/test_geoquant.py`; the
frozen graph-coordinate mutations remain in `test_graphcoord_mutation.py`.
