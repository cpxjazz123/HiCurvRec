# K_geo v31 — power-law caps with p=2.0 on graphm4

Issue #933 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`.
`model/*.py` byte-identical; v28's `score/weighted_adjacency` are unchanged and the
only mechanism change is the cap pair with the fixed prior `p=2.0`:

    x     = g / G_REF,        G_REF = 0.40509366091111926
    cap_1 = 1 + x^p * (2.0 - 1)
    cap_2 = 1 + x^p * (2.5 - 1)
    p     = 2.0               (fixed prior, chosen for the <=5% range gate)

Wedge `x=1` reproduces `2.0/2.5` exactly. graphm4 gives `x=0.287280`,
`x^2=0.082530`, `cap_1=1.082530`, `cap_2=1.123795`. Zero curvature or `g=0`
returns `K=1` and delegates to `graphm4.build_arrays` bit-for-bit.

## Measured (9,754 valid items, 786,506 motif edges)

| quantity | v31 | v30 (p=1.315) | v20 (m4) |
|---|---|---|---|
| cap_pos / cap_neg | `1.082530 / 1.123795` | `1.193942 / 1.290913` | — |
| K min / q50 / max / mean | `0.877411 / 1.0 / 1.132548 / 1.007110` | `0.860520 / 1.0 / 1.145994 / 1.007659` | `0.890155 / 0.993614 / 1.110925 / 0.997690` |
| dynamic range | `1.290784×` | `1.331747×` | `1.248012×` |
| deviation vs v20 | **`+3.43%` (≤5%)** | `+6.71%` | — |
| K<1 / K>1 share | `0.5 / 0.5` | `0.5 / 0.5` | — |

## Tests

- `tests/test_geokernel_v31_m4.py`: power-law caps (p=2.0), wedge reproduction,
  monotone/continuity, zero-curvature bitwise, formula, boundedness, adjacency,
  unsorted CSR, same degree, zero weight, gradcheck, calibration, active entry,
  model identity.
- `tests/test_v31_mutations.py`: 5 mutations, all detected.
- `tests/test_l1_guard_capacity.py`: reused capacity guard.
- `scripts/ddp_smoke.py`: CPU gloo world=4; `scripts/cuda_smoke.py`: single card.
