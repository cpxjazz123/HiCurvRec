# Issue #1100 report - recip v40 L1 capacity 512

New tree `TIGER_2018_graphrecip_v40_l1cap_rq` copied from the frozen recip k64
baseline.  Only mechanism/config change:

- `CODEBOOK_SIZE=(256,256,256)` -> `(512,256,256)`
- `ARM_NAME`/result directory changed
- target, calibration, graph and `model/*.py` unchanged

`CODEBOOK_NUM=3`; KMeans `random_state=42` remains in `model/layers.py`.
No edge-weight/two-hop/L1 prior/L3 bias/residual or other old component.

## Verification

| check | result |
|---|---|
| candidate suite | **69 passed in 188.88s** |
| 4-rank gloo DDP | `DDP_OK world=4` |
| target sha/digest | `e0bb9189...` / `49c1d01c...` unchanged |
| model 4/4 | true |
| no Stage2/SID/Stage3/Stage4/R2 | yes |
