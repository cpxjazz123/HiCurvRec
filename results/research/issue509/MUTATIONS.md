# Issue #509 mutation log

Each mutation is applied to `productcurv.py` on top of the committed candidate,
one dedicated test is run (must FAIL), then the file is restored with
`git checkout --` (or the reverse patch) and the suite is rerun.

| id | mutation | expected catcher | command | result |
|---|---|---|---|---|
| A | replace the three `rms_normalize(d)` calls in `_product_sq` with `d * 3.0` (removes scale invariance) | `test_per_factor_rms_normalization_is_exact` | `python3.9 -m pytest tests/test_productcurv.py -q -k rms_normalization` | FAIL 1/1 as expected (`mutation_a.log`) |
| B | make `radial_compress` the identity (`return u`, removes the bounded radial compression) | `test_heavy_tails_and_coincident_points_keep_the_loss_and_gradients_finite` | `python3.9 -m pytest tests/test_productcurv.py -q -k heavy_tails` | FAIL 1/1 as expected (`mutation_b.log`) |
| C | replace `torch.softmax(self.gamma, dim=0)` with a constant uniform vector (no adaptive gate) | `test_gate_prefers_the_hyperbolic_factor_on_negative_curvature_distances` and `test_geometry_and_encoder_receive_nonzero_gradients` | `python3.9 -m pytest tests/test_productcurv.py -q -k 'gate_prefers or nonzero_gradients'` | FAIL 3/3 as expected (`mutation_c.log`) |
| D | replace `c_minus/c_plus` sigmoid with the fixed constant `0.125` (no curvature adaptation) | `test_geometry_and_encoder_receive_nonzero_gradients` (`alpha_h.grad is None`) | `python3.9 -m pytest tests/test_productcurv.py -q -k nonzero_gradients` | FAIL 1/1 as expected (`mutation_d.log`) |
