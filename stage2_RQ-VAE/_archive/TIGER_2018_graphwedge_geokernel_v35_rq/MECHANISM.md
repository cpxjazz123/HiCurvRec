# K_geo v35 — sign-grouped RMS balanced two-sided kernel

Issue #924 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
`model/*.py` byte-identical; the mechanism is in `geokernel_v35_wedge.py` and the
reused post-training guard in `l1_guard.py`.

## Formula

    P = {j: c_j > 0},  N = {j: c_j < 0}
    w_j    = |c_j| / sum_{k in group} |c_k|        # within-group
    phi_j  = exp(-(d_j / sigma_j)^2)               # sigma = frozen block_scales
    S_P    = sum_{j in P} w_j phi_j
    S_N    = sum_{j in N} w_j phi_j
    S      = S_P / RMS_edges(S_P) - S_N / RMS_edges(S_N)
    K      = exp(L * tanh(g * S / L)),  L = log(1.706), g = 1.0

An empty group contributes 0 (one-sided degeneration is reported). Zero curvature
or `g=0` returns `K=1` and delegates to `graphwedge.build_arrays` bit-for-bit.

## Measured (9,913 valid items, 230,728 motif edges)

| quantity | v35 | v34 | v28 |
|---|---|---|---|
| RMS(S_P) / RMS(S_N) | `0.542581 / 0.008350` | — | — |
| S min / q01 / q50 / max | `-78.152 / -0.413 / 0.922 / 1.837` | `0.139 / – / 0.930 / 1.838` | — |
| K min / q50 / max / mean | `0.58617 / 1.65089 / 1.70413 / 1.62244` | `1.14604 / 1.65250 / 1.70413 / 1.63842` | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| dynamic range | **`2.907×`** | `1.487×` | `4.079×` |
| K<1 / K>1 share | **`0.01304 / 0.98696`** | `0.000 / 1.000` | `0.500 / 0.500` |
| K<1 edges | `3,008 / 230,728` | 0 | — |

- The negative group is balanced by its own RMS (`0.00835`), so `S` takes negative
  values and **K<1 edges exist** (3,008), satisfying the Issue's close condition.
- Saturation keeps `K ∈ [0.58617, 1.706]`; `K_max=1.70413 ≤ 1.706`.
- Range `2.907×` is `1.96×` v34's and `0.713×` v28's; the response is mostly
  positive (`q50=0.922`), so only 1.3% of edges contract.

## L1 guard

Reused `l1_guard.py`: `L1_collision > 0.5` → `COLLAPSE` / `counts_for_mechanism=false`.
