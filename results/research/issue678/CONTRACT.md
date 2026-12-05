# Issue #678 contract — learnable manifold curvature (owner correction 2026-12-05)

## Mechanism

- The curvature is a trainable scalar in the Stage2 optimizer:
  `c = c_max * sigmoid(theta)`, with `c_max = 0.5`, `theta_0 = logit(0.25 / 0.5)`, so
  `c_init = 0.25 > 0`.
- `R = 1/sqrt(c)` is recomputed from the current `c` on every forward.
- All three RQ levels use `SphericalVQLayer`; no graph curvature (Ollivier-Ricci,
  Forman, angle defect, clustering, positive-closure, etc.) enters the `c`
  computation.  `kappa_pos` is retained only as a report-level diagnostic.
- The spherical maps (`exp_map`, `log_map`, `geodesic_distance`, `project_sphere`)
  accept the tensor `c`, so `theta` receives gradients through the SID loss.
- `c=0` remains an explicit, bitwise Euclidean fallback for the control.

## Activation

- Startup refuses unless all 3 layers are spherical and `c_init > 0`.
- The training stream records `c`, `R`, `c_grad`, and the final
  `graphcoord_summary.spherical` block records `c`, `R`, `theta`, and
  `geodesic_assignment_share`.
- If `c` starts positive and learns toward zero, that is a self-degenerating
  negative result, not a pass.  If `c` starts at zero or the spherical branch is
  never called, the round is invalid.

## Falsifiable prediction

- With the mechanism active, Stage3 `test_R@10` on the same 24,772 rows should
  reach `S(m3) = 2,397` hits; the frozen `baseline_ref` is 2,367.
- If the active mechanism is below 2,397, record an honest negative; the issue
  remains open for the next m3 iteration.
- `c=0` must reproduce the frozen m3 baseline bitwise (model output, SID, target
  digest).

## Decision

`c>0` and spherical path active and `>= 2,397` -> m3 passes; active but `< 2,397`
-> negative knowledge, continue; `c=0`/fallback -> invalid, fix before judging.
