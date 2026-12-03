# Issue #542 mutations

| # | mutation | detector |
|---|---|---|
| A | replace the gyro composition with the plain sum in the warm phase | sign/energy tests and Stage2 curvature trajectory |
| B | drop the energy projection | `test_energy_identity_holds_for_every_curvature` |
| C | commute the order (q3, q2, q1) | `test_composition_is_noncommutative_and_sign_sensitive` |
| D | forget to persist `saved_curvatures`/`curvature_bank` | `test_checkpoint_reload_reproduces_the_composed_output` |
| E | skip the `bank.alpha` all_reduce/broadcast | four-rank smoke `curv_diff=0` |
| F | remove the spherical radial compression (β branch) | `test_extreme_radius_keeps_the_denominator_and_is_finite` |
