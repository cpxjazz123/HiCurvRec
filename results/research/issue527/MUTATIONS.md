# Issue #527 mutations

| # | mutation | detector |
|---|---|---|
| A | put L3 back inside the chart space | `test_leaf_euclidean_l3_receives_the_pullback_residual` |
| B | skip the periodic recalibration broadcast | recalibration drift test + four-rank smoke buffer equality |
| C | omit the fixed-point radius in `apply_radial` | non-unit energy test (retained from #525) |
| D | freeze alpha / drop gamma | retained gradients + mutation tests |
