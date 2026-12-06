# Issue #715 mutation checks

`tests/test_mutation.py` loads `model/geodesic.py` as source, applies one
mutation at a time in an isolated namespace, and requires the associated
property to fail. All seven mutants are detected.

| # | mutation | detected by |
|---|---|---|
| 1 | `C_MAX = 0.5` → `1.0` | `test_curvature_scale_mutation_is_detected` |
| 2 | `c_max * tanh(theta)` → `c_max * theta` | `test_tanh_mutation_is_detected` |
| 3 | sphere `(R*angle)**2` → `R*angle` | `test_sphere_squared_distance_mutation_is_detected` |
| 4 | hyperbolic `(R*acosh)**2` → `R*acosh` | `test_hyperbolic_squared_distance_mutation_is_detected` |
| 5 | Huber `s <= delta` → `s >= delta` | `test_huber_comparison_mutation_is_detected` |
| 6 | quadratic `0.5*s^2` → `s^2` | `test_quadratic_coefficient_mutation_is_detected` |
| 7 | zero-branch straight-through removed | `test_zero_gradient_straight_through_mutation_is_detected` |
