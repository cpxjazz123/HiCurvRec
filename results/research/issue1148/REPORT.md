# Issue #1148 report - v60 frozen-L1 residual shape mode

**Status: COMPLETED (offline mechanism implementation; no training).**

## Deliverables

| item | path |
|---|---|
| mechanism | `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/shape_mode.py` |
| frozen-L1/residual wiring | `.../v60_wiring.py` |
| trainer wiring | `.../train_rqvae.py` |
| independent dense reference | `.../shape_reference.py` |
| offline precheck | `.../offline_precheck.py`, `offline_precheck.json` |
| tests | `.../tests/test_v60_shape.py` |

## Verified

- `model/*.py` 4/4 byte-identical to the frozen baseline.
- Frozen L1 tokens equal authoritative Phase-1 SID `221404d6...`:
  **0 mismatches / 9,922 items**.
- Backward step: frozen parameters all `grad is None`; trainable L1 codebook
  `grad is None`; L2/L3 and encoder receive gradients.
- Constant curvature synthetic graph: `beta=0`, `Delta=0`.
- Real graph: 235 components, 220 beta-zero, 15 active, 1,580 active items.
- Signed weights: `rho(w, degree sum)=0.050931` (PASS).
- `Delta` max 0.831233; `P0 Delta` max 8.77e-10; Laplacian row sum 1.71e-13.
- Tests: **8 passed** (`tests/pytest_v60.log`).

## Honest boundaries

No Stage2/SID/Stage3/Stage4/R2/training/replay was run. The future-run gates
(`L1 displacement` INVALID; `L2|L1 <= 0.3216` or `full <= 2,136` closes the
channel) and the same-run half-split comparison remain for a separately
authorized run. The `11,604` L1-hits figure is a future-run expectation, not
measured here.
