# Issue #1072 report - v31 prior L3 calibration (no training)

## Implemented

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v31_l3prior_rq`, copied from v26.
`v31_l3prior.py` loads the frozen Phase-1 trigram counts, reuses the v28
target-centroid proposals, and accepts only when the new trigram prior is not
lower and the v26 collision budget is met. `model/*.py` 4/4 unchanged.

## Result

- prior path sha `3b605418...`; prior nonzero on v26 tokens **7/9,922**.
- proposals 264; accepted **55**; rejected by prior **1**; rejected by budget **208**.
- collision **0.04585768998185846 -> 0.04585768998185846**.
- L1/L2 prefixes unchanged; `g=0` bitwise v26.
- **v31 output is bitwise v29** (`differing_tokens=0`), and the v26-checkpoint
  export smoke is also bitwise v29.
- Tests **82 passed**; no Stage2/SID/Stage3/Stage4/R2.
