# K_geo v29 — gain-adaptive caps on graphm4

Issue #929 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`.
`model/*.py` byte-identical; v28's `score/weighted_adjacency` are unchanged and the
only mechanism change is the cap pair:

    cap_1 = 1 + (2.0 - 1)/G_REF * g
    cap_2 = 1 + (2.5 - 1)/G_REF * g
    G_REF = 0.40509366091111926   (graphwedge v28 calibration gain)
    g     = the motif's issue553 calibration gain (graphm4: 0.116375…)

`amplitude(z, c, g)` uses those caps; `kernel_value` is the v28 exponential of the
clipped gain-amplitude. `g=0` or `sum|c|=0` returns `K=1` and delegates to
`graphm4.build_arrays` bit-for-bit.

## Measured (9,754 valid items, 786,506 motif edges)

| quantity | v29 | v28 (m4) | v20 (m4) |
|---|---|---|---|
| gain | `0.116375` | `0.116375` | — |
| cap_pos / cap_neg | `1.287280 / 1.430920` | `2.0 / 2.5` | — |
| K min / q50 / max / mean | `0.846633 / 1.000000 / 1.156954 / 1.008172` | `0.792879 / 1.0 / 1.252257 / 1.015103` | `0.890155 / 0.993614 / 1.110925 / 0.997690` |
| dynamic range | `1.3665×` | `1.5794×` | `1.2480×` |
| K<1 / K>1 share | `0.5 / 0.5` | `0.5 / 0.5` | — |

Wedge reproduction: at `g=0.40509366091111926`, `cap_1=2.0`, `cap_2=2.5`
(abs error `0.0`). The m4 caps fall to `1.287/1.431`, so the response range
shrinks toward v20's weaker kernel.

## Tests

- `tests/test_geokernel_v29_m4.py`: caps reproduction/monotonicity, zero-curvature
  bitwise, formula, boundedness, adjacency, unsorted CSR, same-degree, zero weight,
  gradcheck, calibration, active entry, model identity.
- `tests/test_v29_mutations.py`: 5 mutations, all detected.
- `tests/test_l1_guard_capacity.py`: reused capacity guard (v28/v35 OK, single-code collapse).
- `scripts/ddp_smoke.py`: CPU gloo, world=4; `scripts/cuda_smoke.py`: single card.
