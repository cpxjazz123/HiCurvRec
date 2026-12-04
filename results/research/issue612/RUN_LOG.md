# Issue #612 run log

## Implementation
- Start: #610 `subspace_a050`; single constant `ALPHA_POS_IN_DECAY=0.75`.
- `D_0.75 = sqrt(D_-^2 + 0.75 D_+^2)`; hyp widths Q25/Q50 on `D_0.75`;
  sph widths and beta values unchanged.
- Target `results/research/issue612/wedge_a075_coords.npz`:
  `d_neg_sq_share=0.960914`, `alpha_d_pos_sq_share=0.039086`,
  `sigma_alpha=3.8451/5.1857`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_db7a8b9e04884750bb706644a2c993bb`: collision `0.039508`.
- Stage3 `2,511 / 24,772`, `R@10=0.101364`.
- Stage4 `audit_20261204T070116Z` PASS; R2 `r2:genrec/313/`.
