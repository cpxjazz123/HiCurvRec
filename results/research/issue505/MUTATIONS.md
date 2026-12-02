# Issue #505 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| use Euclidean distance in the VQ while keeping the loss scale-corrected | cube/clique curvature tests still pass but `c=0` equivalence breaks | `test_single_level_is_componentwise_equal_to_euclidean_at_zero_curvature` |
| drop the `rho(c)` normalisation | positive curvature becomes an unconditional loss shortcut | `test_scale_corrected_geometry_adapts_curvature_by_structure` |
| remove the Taylor branch near `c=0` | NaN/Inf gradients at the branch point | `test_taylor_branches_are_smooth_around_zero` |
| use the sphere projection for `c<0` | hyperbolic points leave the ball and distances diverge | `test_safe_projection_and_extreme_inputs_stay_finite` |
| freeze `alpha_g` (no graph curvature) | readout-curvature gradient vanishes | `test_encoder_codebook_head_and_curvature_all_receive_gradient` |

Executed on the real tree (`mutation_a.txt`, `mutation_b.txt`):

- `rho(c)=1`: **1 failed** — the tree/sphere direction test collapses.
- Euclidean squared distance in `geodesic_sq`: **1 failed** — the selection
  consistency test rejects it.
