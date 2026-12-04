# Issue #607 run log

## Implementation
- Copied the #579 RicciSignedKernel v3 trees; changed only the kernel separation.
- `K_hyp` now uses `d_- = sqrt(sum_{c<0} d_k^2)`; `K_sph` uses `d_+`.
- Independent negative/positive Q25/Q50 widths; target identities record
  `d_neg_sq_share`, `negative_sigma_*`, `positive_sigma_*`, kernel ranges.
- Wedge: `beta_minus=0.637429`, `beta_plus=0.267746`, `d_neg_sq_share=0.948555`.
- M3: `beta_minus=0`, `beta_plus=0.095225`, pure positive branch.
- Frozen `model/layers.py` / `model/model.py` unchanged.

## Gate A
- Stage2 `stage2_3c72727215df4b039e4a8a6814a25e45`: collision `0.036888`.
- Stage3 `2,498 / 24,772`, `R@10=0.100840`, gate A PASS.
- Stage4 `audit_20261204T050650Z` PASS; R2 `r2:genrec/307/`.

## Gate B
- Stage2 `stage2_2b1d7881471c4448844192b343794ec5`: collision `0.071961`.
- Stage3 `2,272 / 24,772`, `R@10=0.091716`, gate B FAIL.
- Stage4 `audit_20261204T052424Z` PASS; R2 `r2:genrec/308/`.
