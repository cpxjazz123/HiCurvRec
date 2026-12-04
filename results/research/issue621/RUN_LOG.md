# Issue #621 run log

## Implementation
- Start: #607 Ricci-sign kernel; replaced global alpha with pair-adaptive
  `alpha(u,v)=2 r_+^2/(r_-^2+r_+^2+1e-12)` after median normalization.
- `D_pair = sqrt(D_-^2 + alpha(u,v) D_+^2)`; sph stays pure `D_+`.
- Target `results/research/issue621/wedge_pairadapt_coords.npz`:
  alpha mean `0.942918`, q50 `0.950995`, range `0.00229..1.98146`,
  `d_neg_sq_share=0.947379`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_8f83e23a16ef464c89398513a0731255`: collision `0.035275`.
- Stage3 `2,512 / 24,772`, `R@10=0.101405`.
- Stage4 `audit_20261204T092113Z` PASS; R2 `r2:genrec/322/`.
