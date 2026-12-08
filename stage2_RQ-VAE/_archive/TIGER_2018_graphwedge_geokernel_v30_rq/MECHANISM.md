# K_geo v30 — steady-peak strong-damping unified pure-manifold kernel (graphwedge)

Issue #904 phase 1.  Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`
(file-by-file); only `train_rqvae.py` is rewired; `model/*.py` stays byte-identical.

## Signal and curvature

- Behavior signal: unordered structural edge support from `graphwedge.py` (same frozen
  undirected graph as the wedge baseline); `c`, `blocks`, `sigmas`, `gain` come from the
  frozen issue572 wedge calibration (`motif_wedge_curvdiff_coords.npz`,
  `curvdiff_stats.json`). No `beh` supervision, no lookups, no fixed curvatures, no
  motif branches, no `K_- * K_+` rewrite, and `c` is never derived from graph curvature
  (Forman/Ollivier-Ricci/degree/triangle closure/Jaccard).
- Coupled path: the curvature `c` (from the frozen calibration) multiplies the same
  behaviour-derived block distances in `score()`, and the result is exponentiated into
  the graph-coordinate kernel that the RQ-VAE graph loss consumes; removing either side
  changes the kernel.

## Formula (pure manifold; no motif branch)

With block geodesic distances `blocks` and per-block medians `sigmas`:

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
cp    = 1.85 + 0.35 * tanh(aniso)          # steady positive peak
cn    = 2.60 + 1.60 * nm                   # strong far-distance damping
amp   = cp * tanh(max(u, 0) / cp) + cn * tanh(min(u, 0) / cn)
K     = exp(clip(gain * amp, -50, 50))
```

`median(z)` makes the median edge exactly `K = 1`.  `cp ∈ [1.5, 2.2]` keeps the positive
side below the destructive v29 spike (`max 2.2723`) while `cn ∈ [2.6, 4.2]` strengthens
cross-cluster damping relative to v28 (`[2.0, 3.5]`).

## Degeneracy and invariants

- `sum(|c|) == 0` or `gain == 0`: return `K ≡ 1.0`; `build_target` then reproduces the
  Euclidean `graphwedge.build_arrays` output bitwise for raw/coords/mu/sd/valid/item_ids.
- `K > 0`, finite; edge weights follow the original CSR storage order; self-loops are
  dropped and the result is explicitly symmetrised with zero diagonal
  (`(out - out.T).nnz == 0`).
- `curvdiff_v30` exposes the same differentiable mixed block geometry; `gradcheck`
  passes with non-zero curvature gradients.

## Tests

`tests/test_geokernel_v30_wedge.py`: zero curvature bitwise equivalence, `c -> 0`
continuity, all-positive/mixed sign, self-loop drop + explicit symmetrisation, same-degree
topology control, unsorted CSR weighting, `curvdiff` gradcheck non-zero, zero-weight
equivalence, four-motif no-branch consistency, formula cross-check (v30 caps), and the
`world_size=4` DDP smoke script (`scripts/ddp_smoke.py`).
