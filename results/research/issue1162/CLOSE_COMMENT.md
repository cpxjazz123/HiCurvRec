## #1162 repair complete

- **D1**: target identity/docs/source hashes unified; final T0 `bc09e02f...`, Tk `2e78078b...`, digest `bbb04f2d...`; target `.npz` SHA `7d10e4b7...`.
- **D2**: `export_check.py` discovers v60/v61 adapters, normalizes `assert_frozen_l1`/`assert_frozen_l12`, and raises on missing v61 adapter; 14 Stage2 identity tests pass.
- **D3**: `pytest_v61.log` records **77 passed**; `MODULE_CHECKS.json` hashes recomputed.
- **D4/D5**: full 3-column SID zero-flow equality and host-asset `skipif` guards added.
- **D6/D7**: signed `exp(-eta*kappa)` weights; Pearson/Spearman degree confounds `0.051968`/`0.051259` (both <= 0.3); relative target norm `0.081481`, moved `0.159242`, `lambda_max=2.0`, `lambda2=2.0`.
- No Stage2/SID/Stage3/Stage4/R2 training/evaluation, rerank, or tuning; model 4/4 unchanged.
