# K_geo v32 — single signed curvature-exponential kernel

Issue #919 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
`model/*.py` byte-identical; the mechanism is in `geokernel_v32_wedge.py`.

## Formula

For every real edge, with the four frozen issue572 block curvatures `c_j`, the
frozen block scales `sigma_j` (normalised-RBF widths), and the block geodesic
distances `d_j`:

    w_j   = |c_j| / (sum_k |c_k| + 1e-30)
    phi_j = exp(-(d_j / sigma_j)^2)
    S     = clip(sum_j w_j sign(c_j) phi_j, -1, 1)
    K     = exp(clip(g * S, -50, 50))

`g` is the frozen zero-vs-adaptive log-distortion ratio
`0.40509366091111926`; `sigma_j` are the frozen issue572 `block_scales`.
Negative-curvature blocks contribute `K<1`, positive-curvature blocks `K>1`,
inside one exponential — no `K_- * K_+` product, no motif branch, no lookup.

`g == 0` or `sum|c| == 0` returns `K == 1` and delegates to
`graphwedge.build_arrays` bit-for-bit. The weighted adjacency is built in stored
CSR order, self-loops are dropped, and the result is symmetrised with a zero
diagonal.

## Measured range at the frozen gain (9,913 valid items, 2,301,956 motif edges)

| quantity | v32 | v28 |
|---|---|---|
| kernel min / q50 / max / mean | `1.02664 / 1.19171 / 1.41422 / 1.20078` | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| dynamic range (max/min) | `1.378` | `4.079` |
| enhanced / damped share | `1.000 / 0.000` | `0.500 / 0.500` |

`S` is positive on every edge (`0.06489 … 0.85556`): the single negative block
(weight `0.1418`) cannot outweigh the three positive blocks (`0.8582`), so the
signed kernel is one-sided at the frozen gain and provides less dynamic range
than v28. This is the insufficient-range case the Issue asks to record.

## Tests

- `tests/test_geokernel_v32_wedge.py`: formula, zero-curvature bitwise, gain=0,
  negative/positive blocks, mixed signs, positivity/boundedness, zero diagonal/
  symmetry, unsorted CSR, same-degree topology, zero weight, gradcheck, model
  byte identity.
- `tests/test_v32_mutations.py`: 5 mutations, all detected.
- `scripts/ddp_smoke.py`: CPU gloo DDP, `world_size=4`.
- `scripts/cuda_smoke.py`: single-card CUDA forward/backward.
