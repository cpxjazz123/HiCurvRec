# Issue #609 run log

## Implementation
- Base: #604 OrthoGeoSpec double-head candidate.
- New `curv_thomson.py`: scale-invariant Thomson potential and positive-curvature
  gate `beta_unif`.
- Added `w_epoch * beta_unif * (L_thomson(E1) + L_thomson(E2))`; E1/E2 are the
  live L1/L2 codebooks inside DDP.
- Frozen `model/layers.py` / `model/model.py` unchanged.

## Gate A
- Stage2 `stage2_0e17ef7e20934793895ffc65dd8baaeb`: collision `0.040415`.
- Stage3 `2,490 / 24,772`, `R@10=0.100517`, gate A PASS.
- Stage4 `audit_20261204T060325Z` PASS; R2 `r2:genrec/309/`.

## Gate B
- Stage2 `stage2_0b4bd4675d36480fa6d9fa054d91e50b`: collision `0.109655`.
- Stage3 `2,166 / 24,772`, `R@10=0.087437`, gate B FAIL.
- Stage4 `audit_20261204T061624Z` PASS; R2 `r2:genrec/310/`.
