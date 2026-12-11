# K_geo v34 — bounded saturated RMS signed curvature-exponential kernel

Issue #923 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
`model/*.py` byte-identical; the mechanism is in `geokernel_v34_wedge.py` and the
post-training guard in `l1_guard.py`.

## Formula

    w_j    = |c_j| / (sum_k |c_k| + 1e-30)
    phi_j  = exp(-(d_j / sigma_j)^2)      # sigma = frozen issue572 block_scales
    S      = sum_j w_j sign(c_j) phi_j
    rms    = sqrt(mean_edges(S^2))
    S_hat  = S / rms
    K      = exp(L * tanh(g * S_hat / L)),  L = log(K_MAX), K_MAX = 1.706, g = 1.0

`K_MAX` is the frozen v28 measured upper bound (fixed prior, not tuned). The smooth
saturation keeps `K` in `[1/K_MAX, K_MAX]` while preserving the sign of `S_hat`.
Zero curvature or `g=0` returns `K=1` and delegates to `graphwedge.build_arrays`
bit-for-bit.

## Measured (9,913 valid items, 230,728 motif edges)

| quantity | v34 | v33 | v28 |
|---|---|---|---|
| RMS(S) | `0.465544` | `0.465544` | — |
| S_hat min/q50/max | `0.13939 / 0.93001 / 1.83775` | same | — |
| K min/q50/max/mean | `1.14604 / 1.65250 / 1.70413 / 1.63842` | `1.14957 / 2.53453 / 6.28240 / 2.72182` | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| dynamic range | **`1.487×`** | `5.465×` | `4.079×` |
| K<1 / K>1 share | `0.000 / 1.000` | `0.000 / 1.000` | `0.500 / 0.500` |

- Saturation works: max K `1.70413 ≤ 1.706`, i.e. 27.1% of v33's max.
- `K<1` remains 0 because `S>0` on every edge (negative block weight 0.14184 <
  positive 0.85816); RMS is a positive scale. This is reported, not tuned.
- The compressed one-sided range (1.487×) is smaller than v28's 4.079×; v34 does
  not restore v28's contraction side.

## L1 collapse guard

`l1_guard.py` marks `L1_collision > 0.5` as `COLLAPSE` / `counts_for_mechanism=false`.
Applied to the #922 v33 record (`L1 0.97460`), it returns `COLLAPSE`; the guard is a
post-training report check and does not touch training code.
