# Issue #1070 report - v30 stop-gradient L3 usage (no training)

## Implemented

`stage2_RQ-VAE/TIGER_2018_graphrecip_v30_l3usage_rq`, copied from v26.
`v30_l3usage.py` adds a training-time usage entropy + max-bucket term on the
third codebook; its input is detached. The trainer records `l3_usage_loss` and
`l3_usage` stats; `model/*.py` 4/4 unchanged.

## Evidence

- v26 L3 usage: 256 codes, max bucket 97, entropy 5.523555 (normalized 0.996101),
  trigram collision 0.0458577.
- Actual model backprop: usage loss 2.03e-5 at strength 0.1; encoder/L1/L2 grads
  all None; L3 codebook grad sum 0.00502.
- Export smoke: v26 checkpoint -> v30 export bitwise v26 (`differing_tokens=0`).
- Tests: **83 passed**. No Stage2/SID/Stage3/Stage4/R2.
