# Issue #517 mutation log

| id | mutation | expected catcher | result |
|---|---|---|---|
| A | `CurvBank.curvatures()` returns zeros | `test_curvature_group_and_both_ends_drive_alpha` | FAIL 1/1 (`mutation_a.log`) |
| B | re-add the #513 even compression to the hyperbolic branch | monotonicity + 20/20 sign recovery | FAIL 2/2 (`mutation_b.log`) |
| C | remove the spherical quartic compression | `test_distance_is_strictly_monotone_over_the_curvature_range` (large-radius row) | FAIL 1/1 (`mutation_c.log`) |
| D | decoder first layer ignores curvature (`F.linear` always) | `test_curvature_group_and_both_ends_drive_alpha` (recon-only α grad is zero) | FAIL 1/1 (`mutation_d.log`) |
