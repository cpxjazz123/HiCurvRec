# Issue #675 contract — SphericalCurvQuantRQ

## Frozen target

`graphm3.build_arrays` / `results/research/issue488/motif_tri_coords.npz` unchanged. No target recomputation.

## Curvature

For the m3 motif graph `B` (binary support of `triangle_adjacency`), take a deterministic 4,096-edge sample (seed 42) and compute exact Ollivier–Ricci curvature with uniform neighbour measures:
`κ(e) = 1 − W1(μ_u, μ_v)`, `W1` the exact LP transport cost. Mean `κ̄`.
`c = clamp(κ̄/(1+κ̄), 0, c_max)`, `c_max=0.02` (R=√(1/c)≥7.07, keeping `||z||/R` away from the trigonometric unstable region). The current measurement gives c=0.

## Spherical maps

For c>0, `R=1/√c`:
- `u = R sin(||z||/R)/||z|| · z` (identity at 0)
- `z_q = R asin(||q||/R)/||q|| · q` (identity at 0; clamp `||q||/R ≤ 1−1e-7`)
- `d_c(u,e) = R acos(clamp(<u,e>/R², −1+1e-7, 1−1e-7))`.

Codebook rows are projected to radius R after every use; KMeans centers are projected at init; assignment is geodesic argmin/Sinkhorn; quantization loss is the tangent-space MSE pair; STE passes `x_q = x + (z_q−x).detach()`.

At c=0 the `RQLayer` selects the frozen `VQLayer` and is bitwise baseline.

## Boundaries

- No graph target change, no public Infra change.
- `c` not selected by test; `c_max` only a numerical safety cap.
- Single run; no seed/parameter sweep.

## Decision

`≥2,397` pass; `<2,397` record failure and continue m3 experts, no motif jump.
