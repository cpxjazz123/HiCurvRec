# K_geo v28 — non-negative curvature-magnitude weighting, high dynamic range (graphwedge)

Candidate tree: `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v28_rq`
(source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`).

## Mechanism

Pure-manifold kernel over real wedge edges.  Inputs per edge: four block
geodesic distances `b`, per-block medians `sigmas`, and the frozen calibration
curvatures `c` (two hyperbolic, two spherical).

```
nm    = sum(max(-c, 0)) / (sum(|c|) + 1e-30)
aniso = std(|c|) / mean(|c|)

d      = sqrt(sum_k b_k^2 + 1e-12)
scale  = (1 - nm) * q50(d) + nm * q35(d)
s_abs  = 1 - (d / (scale + 1e-12))^2
s_glob = 1 - mean_k((b_k / s_k)^2)
w_loc  = |c| / (sum(|c|) + 1e-30)          # non-negative magnitude weights
s_loc  = sum_k w_loc[k] * (1 - (b_k / s_k)^2)
z      = s_abs / (1 + aniso) + 0.5 * s_glob + (0.5 + 0.5 * tanh(2*nm)) * s_loc

u      = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)
cap_p  = 2.0 + 0.5 * tanh(aniso)
cap_n  = 2.0 + 1.5 * nm
amp    = cap_p * tanh(max(u, 0) / cap_p) + cap_n * tanh(min(u, 0) / cap_n)
K      = exp(clip(gain * amp, -50, 50))
```

The local weights are non-negative, so short geodesics in every block push the
score in the same direction; the signed `c_k / sum|c|` weighting of v27 (whose
hyperbolic blocks cancelled the spherical ones) is removed.  The median edge
has `u = 0`, hence `amp = 0`, `K = 1`.  `sum(|c|) == 0` or `gain == 0` returns
`K == 1` exactly and delegates to `graphwedge.build_arrays` bit-for-bit.

## Curvature parametrisation (pure manifold, frozen)

`c` is read from `results/research/issue572/motif_wedge_curvdiff_coords.npz`
(sha `28750276…`) with the per-block scales.  It is **not** derived from graph
topology (no Forman/Ollivier-Ricci/degree/triangle/Jaccard input).
`gain = (zero_log_distortion − adaptive_log_distortion) / zero_log_distortion`
from `results/research/issue572/curvdiff_stats.json`.

## Degeneracy and boundedness

- Zero curvature / zero gain: explicit `K ≡ 1`; the target equals the Euclidean
  `graphwedge.build_arrays` output bitwise.
- Active kernel: weights are `exp(clip(·, −50, 50)) > 0`, finite, and bounded by
  the caps; the weighted adjacency is weighted in the stored CSR order,
  self-loops are dropped, and `(A − Aᵀ).nnz == 0` before diffusion.

## Difference versus v27

`w_loc` is always `|c| / sum|c|` (v27 kept a 72.4% signed share at the wedge),
and `cap_pos` rises from `1.5 + 0.5·tanh(aniso)` to `2.0 + 0.5·tanh(aniso)` for
a higher dynamic range.  No motif branch, no lookup, no hard-coded curvature,
no `K_- * K_+` rewrite.

## Entry points

- `geokernel_v28_wedge.py`: `score`, `amplitude`, `kernel_value`,
  `weighted_adjacency`, `build_target`, `save_target`, `load_identity`.
- `curvdiff_v28.py`: differentiable block geometry.
- `zero_diag_v28.py`: explicit zero-diagonal diffusion build.
- `scripts/build_target_v28.py`: phase-2 target/identity build (not run in phase 1).
- `tests/test_geokernel_v28_wedge.py`: mechanism tests.
