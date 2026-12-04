# Issue #610 run log

## Implementation
- Start: `TIGER_2018_graphwedge_sepricci_rq`; single variable
  `ALPHA_POS_IN_DECAY=0.50`.
- Decay distance `D_alpha = sqrt(D_-^2 + 0.5 D_+^2)`; `K_hyp` widths Q25/Q50
  calibrated on `D_alpha`; `K_sph` unchanged on `D_+`.
- Target: `results/research/issue610/wedge_a050_coords.npz`,
  `d_neg_sq_share_in_d_alpha=0.973599`,
  `alpha_d_pos_sq_share_in_d_alpha=0.026401`.
- Frozen `model/layers.py` / `model/model.py` unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_8fcbf83fa9c94de2bdd1027b8f83c37f`: collision `0.037190`.
- Stage3 `2,509 / 24,772`, `R@10=0.101284`.
- Stage4 `audit_20261204T063450Z` PASS; R2 `r2:genrec/312/`.
