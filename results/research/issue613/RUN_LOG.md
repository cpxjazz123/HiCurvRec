# Issue #613 run log

## Implementation
- Start: #612 `subspace_a075`; single constant `ALPHA_POS_IN_DECAY=2.00`.
- `D_2 = sqrt(D_-^2 + 2.0 D_+^2)`; hyp widths Q25/Q50 on `D_2`.
- Target `results/research/issue613/wedge_a200_coords.npz`:
  `d_neg_sq_share=0.902145`, `alpha_d_pos_sq_share=0.097855`,
  `sigma_alpha=4.1891/5.4464`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_a0a08ef7455d43faa1cde0f37a112106`: collision `0.039811`.
- Stage3 `2,418 / 24,772`, `R@10=0.097610`.
- Stage4 `audit_20261204T072712Z` PASS; R2 `r2:genrec/315/`.
