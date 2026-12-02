# Issue #507 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| keep the double subtraction in `init_codebook` | k-means residual differs from Euclidean | `test_init_codebook_is_componentwise_equal_to_euclidean_at_zero_curvature` |
| detach `exp0(...,c)` on one side of the VQ distance | curvature gradient loses the numerator term | `test_isotropic_gaussian_has_no_first_order_curvature_drift` |
| use the global pair ratio instead of `s_iso` | isotropic data drifts to positive curvature | same test |
| use `.norm()` instead of `safe_norm` | NaN/Inf gradient at coincident points | `test_coincident_points_have_finite_gradients` |

Executed on the real tree:

- double subtraction in `init_codebook`: **1 failed** (`mutation_a.txt`).
- no Jacobi calibration (`scale = 1`): **1 failed** — layer drift test
  `−0.129` (`mutation_b.txt`).
- unsafe `.norm()` at coincident points: **1 failed** — NaN gradient
  (`mutation_c.txt`).
