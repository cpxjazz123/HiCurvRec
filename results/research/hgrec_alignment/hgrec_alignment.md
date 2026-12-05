# HG-Rec alignment (group 4)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq` @ `cc17e6a710f3e65a4412e32a9bc629d2fc04e024`
- source digest: `3ec82c25e24839197cc6bb5a107409da33d8a73780d41c13ed8b3ceab7149839`
- config sha256: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: ICML'26 PMLR v306 zhang26ht
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| exp_log_maps_and_ball_bound | 1.788e-07 | 1.0e-06 | True |
| selection_is_argmin_of_the_poincare_distance | 0.000e+00 | 0.0e+00 | True |
| next_residual_is_tangent_subtraction | 0.000e+00 | 0.0e+00 | True |
| quantisation_terms_match_eq8_and_sum | 0.000e+00 | 1.0e-05 | True |
| reconstruction_is_the_squared_poincare_distance | 0.000e+00 | 1.0e-06 | True |
| zero_and_coincident_points_are_finite | 0.000e+00 | 0.0e+00 | True |
| checkpoint_reload_reproduces_the_sid | 0.000e+00 | 0.0e+00 | True |
