# K_geo v29 — log-geodesic-ratio high-resolution unified kernel (graphwedge)

Candidate tree: `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq`
(source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`).

## Mechanism

Pure-manifold kernel over real wedge edges.  Inputs per edge: four block
geodesic distances `b`, per-block medians `sigmas`, and the frozen calibration
curvatures `c` (two hyperbolic, two spherical).  `tau = 0.1`.

```
nm    = sum(max(-c, 0)) / (sum(|c|) + 1e-30)
aniso = std(|c|) / mean(|c|)
blend = tanh(2 * nm)

r      = (b / s)^2
phi    = 0.5 * log((1 + tau) / (r + tau))       # r = 1 -> 0
d      = sqrt(sum_k b_k^2 + 1e-12)
scale  = (1 - nm) * q50(d) + nm * q35(d)
r_full = (d / (scale + 1e-12))^2
s_abs  = 0.5 * log((1 + tau) / (r_full + tau))
s_glob = mean_k(phi_k)
w_loc  = |c| / (sum(|c|) + 1e-30)
s_loc  = sum_k w_loc[k] * phi_k
z      = s_abs / (1 + aniso) + 0.5 * s_glob + (0.5 + 0.5 * blend) * s_loc

u      = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)
cap_p  = 2.0 + 0.5 * tanh(aniso)
cap_n  = 2.0 + 1.5 * nm
amp    = cap_p * tanh(max(u, 0) / cap_p) + cap_n * tanh(min(u, 0) / cap_n)
K      = exp(clip(gain * amp, -50, 50))
```

The log ratio replaces the `1 - r` maps of v28: `r = 1` maps exactly to 0,
near-neighbour edges keep high resolution (no hard ceiling at 1.0), and far
edges decay logarithmically instead of quadratically, so the IQR no longer
explodes and the positive tail can reach a higher dynamic range.  The median
edge has `u = 0`, `amp = 0`, `K = 1`.  `sum(|c|) == 0` or `gain == 0` returns
`K == 1` exactly and delegates to `graphwedge.build_arrays` bit-for-bit.

## Curvature parametrisation (pure manifold, frozen)

`c` is read from `results/research/issue572/motif_wedge_curvdiff_coords.npz`
(sha `28750276…`) with the per-block scales.  It is **not** derived from graph
topology.  `gain = (zero_log_distortion − adaptive_log_distortion) /
zero_log_distortion` from `results/research/issue572/curvdiff_stats.json`.

## Degeneracy and boundedness

- Zero curvature / zero gain: explicit `K ≡ 1`; the target equals the Euclidean
  `graphwedge.build_arrays` output bitwise.
- Active kernel: `K = exp(clip(·, −50, 50)) > 0`, finite, bounded by the caps;
  the weighted adjacency is weighted in the stored CSR order, self-loops are
  dropped, and `(A − Aᵀ).nnz == 0` before diffusion.

## Difference versus v28

The score maps are `phi_r = 0.5·log((1+τ)/(r+τ))` instead of `1 − r`
(`s_abs`, `s_global`, `s_local` all use the log ratio).  No motif branch, no
lookup, no hard-coded curvature, no `K_- * K_+` rewrite.

## Entry points

- `geokernel_v29_wedge.py`: `score`, `amplitude`, `kernel_value`,
  `weighted_adjacency`, `build_target`, `save_target`, `load_identity`.
- `curvdiff_v29.py`: differentiable block geometry.
- `zero_diag_v29.py`: explicit zero-diagonal diffusion build.
- `scripts/build_target_v29.py`: phase-2 target/identity build (not run in phase 1).
- `tests/test_geokernel_v29_wedge.py`: mechanism tests.
