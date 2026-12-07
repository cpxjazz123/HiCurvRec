# K_geo v27 — median-neutral de-truncated unified kernel (graphwedge)

Candidate tree: `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq`
(source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`).

## Mechanism

Pure-manifold kernel over real wedge edges.  Inputs per edge: four block
geodesic distances `b` (one per curvature block), per-block medians `sigmas`,
and the frozen calibration curvatures `c` (two hyperbolic, two spherical).

```
nm    = sum(max(-c, 0)) / (sum(|c|) + 1e-30)
aniso = std(|c|) / mean(|c|)
blend = tanh(2 * nm)

d      = sqrt(sum_k b_k^2 + 1e-12)
scale  = (1 - nm) * q50(d) + nm * q35(d)
s_abs  = 1 - (d / (scale + 1e-12))^2
s_glob = 1 - mean_k((b_k / s_k)^2)
w_loc  = (1 - blend) * c / sum|c| + blend * |c| / sum|c|
s_loc  = sum_k w_loc[k] * (1 - (b_k / s_k)^2)
z      = s_abs / (1 + aniso) + 0.5 * s_glob + (0.5 + 0.5 * blend) * s_loc

u      = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)
cap_p  = 1.5 + 0.5 * tanh(aniso)
cap_n  = 2.0 + 1.5 * nm
amp    = cap_p * tanh(max(u, 0) / cap_p) + cap_n * tanh(min(u, 0) / cap_n)
K      = exp(clip(gain * amp, -50, 50))
```

The median edge has `z = median(z)`, hence `u = 0`, `amp = 0`, `K = 1`.
`sum(|c|) == 0` or `gain == 0` returns `K == 1` exactly and delegates to
`graphwedge.build_arrays` bit-for-bit.

## Curvature parametrisation (pure manifold, frozen)

`c` is read from `results/research/issue572/motif_wedge_curvdiff_coords.npz`
(sha `28750276…`) together with the per-block scales.  It is **not** derived
from graph topology (no Forman/Ollivier-Ricci/degree/triangle/Jaccard input).
`gain = (zero_log_distortion − adaptive_log_distortion) / zero_log_distortion`
from `results/research/issue572/curvdiff_stats.json` (frozen calibration).

## Degeneracy and boundedness

- Zero curvature / zero gain: explicit `K ≡ 1`; the target equals the Euclidean
  `graphwedge.build_arrays` output bitwise.
- Active kernel: all weights are `exp(clip(·, −50, 50)) > 0` and finite; the
  weighted adjacency is weighted in the stored CSR order, self-loops are
  dropped, and `(A − Aᵀ).nnz == 0` before diffusion.

## What changed versus v23

The old affine envelope `clip(intercept + slope·z, lo, hi)` is removed; the
score keeps `s_abs` everywhere (no narrow-band hard zeroing), and the amplitude
is a median-neutral asymmetric saturation with manifold-derived caps.  There is
no motif branch, no lookup table, no hard-coded curvature, and no
`K_- * K_+` rewrite.

## Entry points

- `geokernel_v27_wedge.py`: `score`, `amplitude`, `kernel_value`,
  `weighted_adjacency`, `build_target`, `save_target`, `load_identity`.
- `curvdiff_v27.py`: differentiable block geometry.
- `zero_diag_v27.py`: explicit zero-diagonal diffusion build.
- `scripts/build_target_v27.py`: phase-2 target/identity build (not run in phase 1).
- `tests/test_geokernel_v27_wedge.py`: mechanism tests.
