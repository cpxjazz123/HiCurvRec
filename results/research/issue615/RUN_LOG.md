# Issue #615 run log

## Implementation
- Start: #612-style `riccikernel.py`; fixed decay `alpha=1.0` and new
  `GAMMA_NEG_IN_ENHANCE=1.00`.
- Decay uses `D_full`; enhancement uses
  `D_enh = sqrt(D_+^2 + gamma D_-^2)` (equal to `D_full` here).
- Target `results/research/issue615/wedge_enhance_g100_coords.npz`:
  `d_pos_sq_share=0.051445`, `gamma_d_neg_sq_share=0.948555`;
  enhance sigma `3.916953/5.237770`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_c14c8b43e2304339b91f3e95a1b692c2`: collision `0.040415`.
- Stage3 `2,520 / 24,772`, `R@10=0.101728`.
- Stage4 `audit_20261204T075024Z` PASS; R2 `r2:genrec/316/`.
