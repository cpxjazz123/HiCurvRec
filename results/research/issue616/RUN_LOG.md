# Issue #616 run log

## Implementation
- Start: #579 RicciSignedKernel v3; forced `beta_plus=0.0`, `sph=1.0`.
- Decay uses `D_full` with original sigma `3.916953/5.237770`.
- Target `results/research/issue616/wedge_decayonly_coords.npz`:
  `kernel_sph_min=max=1.0`, `beta_minus=0.637429`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_435b356ab227461b90fd5d6dd5e4998a`: collision `0.037795`.
- Stage3 `2,441 / 24,772`, `R@10=0.098539`.
- Stage4 `audit_20261204T081250Z` PASS; R2 `r2:genrec/318/`.
