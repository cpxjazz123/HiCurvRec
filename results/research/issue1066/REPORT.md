# Issue #1066 report — v28 implementation

## What was built

- New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v28_l3posthoc_rq` copied from v26.
- `v28_l3posthoc.py`: post-hoc L3 code calibration inside fixed `(L1,L2)` buckets,
  using frozen-target centroids and graph-neighbour context; only L3 changes.
- Model hook applies the same calibration at export; no checkpoint buffers/state.
- v26 L1 signal and Phase 1 target retained.

## Verification

| check | result |
|---|---|
| candidate tests | **85 passed** |
| L1/L2 | unchanged by calibration |
| g=0 | v26 tokens bitwise |
| real v26 tokens | 264 L3 switches / 9,922 |
| target digest | `49c1d01c...` |
| export-load smoke | v26 checkpoint + L1 wrapper + L3 calibration |
| model files | 4/4 byte-identical |

No training or recall claim; H4 remains UNTESTED.
