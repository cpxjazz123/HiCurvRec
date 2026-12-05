# Issue #675 mutation record

| # | Mutation | Caught by |
|---|---|---|
| 1 | Double the exp-map radial scale | `test_exp_scale_mutation_changes_inverse` |
| 2 | Remove the geodesic pole clamp | `test_geodesic_clamp_mutation_can_exceed_pi` |
| 3 | Leave codebook vectors unprojected | `test_unprojected_codebook_breaks_radius` |
| 4 | Use the sphere vector directly as the tangent code | `test_log_scale_mutation_changes_tangent_norm` |
| 5 | Make c=0 map non-identity | `test_c_zero_identity_mutation_is_detected` |

All five pass in `tests/test_spherical_mutation.py`.
