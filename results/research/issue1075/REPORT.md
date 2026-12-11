# Issue #1075 report - v33 L3 curvature target (no training)

## Implemented

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v33_l3target_rq`, copied from v26.
`v33_l3target.py` builds a Forman-curvature residual matrix and per-item L3
target; trainer adds an L3-codebook MSE only. Phase-1 target and cumulative
graph loss are unchanged; `model/*.py` 4/4 identical.

## Evidence

- residual: valid 2,052, norm 11.1829, max abs 1.0; matrix symmetric, zero-diag,
  rank 32, max abs 1.0, eigen range [-1.8235, 1.3478].
- ON target digest `355bca34...` != frozen `bc09e02f...`; gain=0 is Phase 1.
- actual model: L3 target loss 3.4195e-5 at strength 0.01; L3 grad sum 4.423e-4;
  encoder/L1/L2 grads all None.
- v26 checkpoint export: bitwise v26 (`differing_tokens=0`).
- Tests: **82 passed**. No Stage2/SID/Stage3/Stage4/R2.
