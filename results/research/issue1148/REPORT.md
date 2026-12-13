# Issue #1148 report - v60 frozen-L1 residual shape mode

**Status: COMPLETED (offline mechanism implementation; no training).**

## Deliverables

| item | path |
|---|---|
| mechanism formula | `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/shape_mode.py` |
| frozen-L1/residual wiring | `.../v60_wiring.py` |
| trainer wiring | `.../train_rqvae.py` |
| independent dense reference | `.../shape_reference.py` |
| offline precheck | `.../offline_precheck.py`, `offline_precheck.json` |
| mechanism tests | `.../tests/test_v60_shape.py` |

## Verified

- `model/*.py` 4/4 is byte-identical to the frozen baseline.
- L1 tokens from `phase1` are unchanged after a backward step; all frozen
  parameters have `grad is None`; trainable L1 codebook has no gradient;
  L2/L3 codebooks and encoder do have gradients.
- Constant curvature synthetic graph -> `beta=0`, `Delta=0`.
- Real graph: 235 components, 3,578 reciprocal edges, 2,052 valid nodes.
- `P0 Delta` max absolute mean 1.39e-17; weighted Laplacian row-sum max
  9.77e-15.
- Offline anti-inert gate PASS: beta-zero fraction 0.93617 (<0.95), Delta max
  0.63301 (>1e-6), degree rho 0.05126 (|rho| <= 0.3).
- Tests: **6 passed** (`tests/pytest_v60.log`).

## Honest boundaries

No Stage2/SID/Stage3/Stage4/R2/training/replay was run. The future-run gates
(`L1 displacement` INVALID; `L2|L1 <= 0.3216` or `full <= 2,136` closes the
Stage-2 curvature channel) remain for a separately authorized run. The `11,604`
L1-hits figure is a future-run expectation, not measured here.
