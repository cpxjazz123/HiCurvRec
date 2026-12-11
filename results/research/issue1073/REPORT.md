# Issue #1073 report - v32 full-SID trigram regularizer (no training)

## Implemented

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v32_trigram_rq`, copied from v26.
`v32_trigram.py` adds a per-(L1,L2) soft L3 collision + max-bucket term with a
detached L3 residual and detached hard prefixes. `model/*.py` 4/4 unchanged.

## Evidence

- v26 hard trigrams: 9,467 distinct, collision 0.0458577, max bucket 13, 5,945 prefixes.
- Actual model (batch 1024): regularizer loss **1.4956e-4**, L3 grad sum **0.03905**;
  encoder/L1/L2 grads all `None`.
- v26 checkpoint export: **bitwise v26** (`differing_tokens=0`).
- Tests **83 passed**; no Stage2/SID/Stage3/Stage4/R2.
