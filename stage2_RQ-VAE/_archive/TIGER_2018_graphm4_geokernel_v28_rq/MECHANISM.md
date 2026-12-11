# K_geo v28 on graphm4 — non-negative magnitude weighting with steady median-neutral saturation

Issue #906 phase 1.  Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`
(file-by-file); only `train_rqvae.py` is rewired; `model/*.py` stays byte-identical.

## Signal and curvature

- Graph: `graphm4.square_motif_adjacency` — the frozen de-chorded 4-ring parallel-replacement
  motif of the frozen undirected training graph.  No `beh` supervision, no plain full-graph
  co-occurrence diffusion, no motif branch inside the kernel.
- Curvature: `c`, `block scales`, `raw` lifted coordinates and `gain` come from the frozen
  graphm4 manifold calibration `results/research/issue553/motif_m4_curvdiff_coords.npz`
  (sha `b04467a7…`) and `curvdiff_stats.json`; `c` is never derived from Forman/Ollivier-Ricci
  curvature, degree, triangle closure or Jaccard overlap.
- Coupling: the frozen m4 curvature multiplies the same m4 block geodesic distances in
  `score()`, and the exponentiated kernel weights the m4 motif adjacency the RQ-VAE graph loss
  consumes; removing either side changes the kernel.

## Formula (identical to graphwedge v28; no hand tuning)

```
nm    = sum(max(-c, 0)) / (sum(|c|) + 1e-30)
aniso = std(|c|) / mean(|c|)
blend = tanh(2 * nm)
d     = sqrt(sum_k b_k^2 + 1e-12)
scale = (1 - nm) * q50(d) + nm * q35(d)
s_abs = 1 - (d / (scale + 1e-12))^2
s_glob = 1 - mean_k((b_k / s_k)^2)
w_loc = |c| / (sum(|c|) + 1e-30)
s_loc = sum_k w_loc[k] * (1 - (b_k / s_k)^2)
z     = s_abs / (1 + aniso) + 0.5 * s_glob + (0.5 + 0.5 * blend) * s_loc
u     = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)
cp    = 2.0 + 0.5 * tanh(aniso)
cn    = 2.0 + 1.5 * nm
amp   = cp * tanh(max(u, 0) / cp) + cn * tanh(min(u, 0) / cn)
K     = exp(clip(gain * amp, -50, 50))
```

`score`, `caps`, `amplitude`, `kernel_value` are byte-identical to graphwedge v28 and are
verified bitwise against it on the same inputs.

## Degeneracy and invariants

- `sum(|c|) == 0` or `gain == 0`: `K ≡ 1.0`; `build_target` then reproduces
  `graphm4.build_arrays` bitwise for raw/coords/mu/sd/valid/item_ids.
- `K > 0` finite; weights follow the stored CSR order; self-loops dropped; explicit
  symmetrisation with zero diagonal (`(out - out.T).nnz == 0`).
- `curvdiff_m4` exposes the differentiable mixed block geometry; `gradcheck` passes with
  non-zero curvature gradients.

## Frozen target (phase 2 input)

`results/research/issue906/graphm4_geokernel_v28_coords.npz` sha `61718b9f…`, digest
`407b073c…`, valid 9,754; kernel min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151.
