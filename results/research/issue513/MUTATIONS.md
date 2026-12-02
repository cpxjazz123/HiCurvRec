# Issue #513 mutation log

Each mutation is applied to the candidate source, one dedicated test is run
(must FAIL), then the original file is restored.

| id | mutation | expected catcher | result |
|---|---|---|---|
| A | `CurvBank.curvatures()` returns zeros (freezes c=0) | `test_curvature_group_has_zero_weight_decay_and_both_ends_drive_alpha` | FAIL 1/1 (`mutation_a.log`) |
| B | `effective_radius` returns the raw radius | `test_heavy_tails_and_singularities_stay_finite` | FAIL 1/1 (`mutation_b.log`) |
| C | swap the negative/positive `asinh`/`asin` branches (breaks the analytic expansion) | `test_gyrocurv_reference.py::test_signed_geodesic_matches_the_reference` | FAIL 1/1 (`mutation_c.log`) |
| D | make the decoder first layer ignore curvature (`F.linear` always) | `test_curvature_group_has_zero_weight_decay_and_both_ends_drive_alpha` | FAIL 1/1 (`mutation_d.log`) |
