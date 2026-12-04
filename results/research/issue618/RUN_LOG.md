# Issue #618 run log

## Implementation
- Start: #579 RicciSignedKernel v3; forced `beta_minus=0.0`, hyp=1.0.
- Sph uses pure `D_+` with original sigma `1.255077/1.480239`.
- Target `results/research/issue618/wedge_enhonly_coords.npz`:
  `beta_minus=0`, `beta_plus=0.267746`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_5d4a08497d8c4da582cfcd654aba3799`: collision `0.030034`.
- Stage3 `2,462 / 24,772`, `R@10=0.099386`.
- Stage4 `audit_20261204T083404Z` PASS; R2 `r2:genrec/319/`.
