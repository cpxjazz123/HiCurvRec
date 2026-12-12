# Issue #1077 contract - v33fix pure-manifold edge kernel

## Inputs (frozen, not rebuilt)

| item | source |
|---|---|
| Phase-1 target | `results/research/issue956/graphrecip_k64_base_coords.npz` |
| forward graph | `assets/behavior_graph_2018/forward.npz` |
| manifold calibration | `results/research/issue729/motif_recip_mixed_coords.npz` |

`c = (c_1..c_4)` are the calibrated manifold curvatures in that NPZ.  The
mechanism MAY NOT read a graph-derived curvature, degree, Forman, Ollivier,
Jaccard or triangle-closure scalar.

## Kernel

For every edge `(i,j)` of the reciprocal graph `W`, compute the four block
distances `b_ij` from the calibrated block coordinates, with per-block median
scale `sigma`:

```
z_ij      = score(b_ij, sigma, c)
K_geo_ij  = exp(gain * amplitude(z_ij, c, gain)) > 0
W'        = symmetrize(W * K_geo), diag = 0
```

`amplitude` is the locked v36/v23 manifold function.  `K_geo` is bounded by
construction (`exp` of a clipped scalar), strictly positive, symmetric after
symmetrization, and has zero diagonal.

## ON target

`T_on = diffusion_coordinates(W')` (k64 code, rank 32, seed 42).  The L3
residual is

```
r_i = 0                       if i invalid or g = 0
r_i = T_on[i] - T_phase1[i]   otherwise
r   = r / max|r_valid|        (fixed, recorded scalar)
```

Only `r` is used by the separate L3 codebook target loss
(`strength = 0.01`).  The cumulative graph-coordinate loss keeps the frozen
Phase-1 `T_phase1` unchanged.

## OFF / ON

| mode | K_geo | W' | T_on | r |
|---|---|---|---|---|
| `g=0` or `c=0` | all 1 | `W` bitwise | `T_phase1` bitwise | 0 |
| `g>0` and `c!=0` | positive, not all 1 | weighted | `diffusion(W')` | nonzero |

At `g=0` the implementation copies `T_phase1` directly; it never rebuilds an
SVD.  `L1/L2` is checked by `np.array_equal` against the committed NPZ, not by
a literal boolean.

## Determinism

`k64_coords.truncated_svd_k64` uses `solver="propack"` with fixed
`random_state=seed`; repeated ON builds in one process produce the same
target digest.  The default ARPACK path was observed to alternate between
runs, so it is not used in this candidate.

## L3-only attribution

The candidate is copied directly from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`, not from
v26.  It contains no `V26` import, no L1 assignment bias, and no v26 codebook
path.  The only added training term is the L3 codebook target loss above.
`model/*.py` is 4/4 byte-identical to the baseline.
