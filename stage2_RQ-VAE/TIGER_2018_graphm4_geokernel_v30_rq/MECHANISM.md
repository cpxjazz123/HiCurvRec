# K_geo v30 — power-law caps on graphm4

Issue #932 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`.
`model/*.py` byte-identical; v28's `score/weighted_adjacency` are unchanged and the
only mechanism change is the cap pair:

    x     = g / G_REF,        G_REF = 0.40509366091111926
    cap_1 = 1 + x^p * (2.0 - 1)
    cap_2 = 1 + x^p * (2.5 - 1)
    p     = 1.315             (fixed prior)

`x=1` (wedge gain) reproduces `2.0/2.5` exactly; the graphm4 gain gives
`x=0.287280`, `x^p=0.193942`, `cap_1=1.193942`, `cap_2=1.290913`.
`g=0` or `sum|c|=0` returns `K=1` and delegates to `graphm4.build_arrays`
bit-for-bit.

## Measured (9,754 valid items, 786,506 motif edges)

| quantity | v30 | v29 | v28 (m4) | v20 (m4) |
|---|---|---|---|---|
| gain | `0.116375` | 同 | 同 | — |
| cap_pos / cap_neg | `1.193942 / 1.290913` | `1.287280 / 1.430920` | `2.0 / 2.5` | — |
| K min / q50 / max / mean | `0.860520 / 1.0 / 1.145994 / 1.007659` | `0.846633 / 1.0 / 1.156954 / 1.008172` | `0.792879 / 1.0 / 1.252257 / 1.015103` | `0.890155 / 0.993614 / 1.110925 / 0.997690` |
| dynamic range | `1.33175×` | `1.36654×` | `1.57938×` | `1.24801×` |
| K<1 / K>1 share | `0.5 / 0.5` | `0.5 / 0.5` | `0.5 / 0.5` | — |

**Range gate:** `1.33175×` is `6.71%` above v20's `1.24801×`, so the Issue's
`≤5%` second-stage gate is **not met** with the fixed `p=1.315`. The cap family
reaches `1.26091×` at `caps=1` (`p→inf`, +1.03%) and `1.29078×` at `p=2.0`
(+3.43%); `p` was **not** changed because the Issue fixes it and forbids test
tuning. The correction is left to the white-box audit.

## Tests

- `tests/test_geokernel_v30_m4.py`: power-law caps, wedge reproduction, monotone/
  continuity, zero-curvature bitwise, formula, boundedness, adjacency, unsorted
  CSR, same degree, zero weight, gradcheck, calibration, active entry, model identity.
- `tests/test_v30_mutations.py`: 5 mutations, all detected.
- `tests/test_l1_guard_capacity.py`: reused capacity guard.
- `scripts/ddp_smoke.py`: CPU gloo world=4; `scripts/cuda_smoke.py`: single card.
