# K_geo v33 — RMS-normalised single signed curvature-exponential kernel

Issue #921 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
`model/*.py` byte-identical; the mechanism is in `geokernel_v33_wedge.py`.

## Formula

    w_j    = |c_j| / (sum_k |c_k| + 1e-30)
    phi_j  = exp(-(d_j / sigma_j)^2)      # normalised RBF, sigma = frozen block_scales
    S      = sum_j w_j sign(c_j) phi_j
    rms    = sqrt(mean_edges(S^2))
    S_hat  = S / rms
    K      = exp(clip(g * S_hat, -50, 50)),   g = G_PRIOR = 1.0

`g` is a fixed a-priori unit gain, not tuned on any split. RMS normalisation is
scale-free (duplicating every edge leaves `K` unchanged). Zero curvature or
`g=0` returns `K=1` and delegates to `graphwedge.build_arrays` bit-for-bit.

## Measured on the real graph (9,913 valid items, 230,728 motif edges)

| quantity | v33 | v28 |
|---|---|---|
| RMS(S) | `0.465544` | — |
| S_hat min / q50 / max | `0.13939 / 0.93001 / 1.83775` | — |
| kernel min / q50 / max / mean | `1.14957 / 2.53453 / 6.28240 / 2.72182` | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| dynamic range | **`5.465×`** | `4.079×` |
| K<1 / K>1 share | `0.000 / 1.000` | `0.500 / 0.500` |

- Dynamic range `5.465×` ≥ the recommended `3.0×` and exceeds v28's `4.079×`.
- **No K<1 edge**: `S>0` on every motif edge because the single negative block
  has weight `0.14184` against `0.85816` for the three positive blocks; RMS is a
  positive scale, so it cannot flip the sign. Recorded, not tuned; a sign-covering
  kernel needs a curvature set whose negative weight can dominate on some edges.
