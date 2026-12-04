# Issue #627 run log

- `FROZEN`; candidate copied from #622 graphm3 synergy and patched to the bounded `_kernel_pair` of #626.
- Target `results/research/issue627/m3_boundeddual_v2_coords.npz`; `beta_decay=0.1904495`, `beta_plus=0.0952248`, floor `0.8095505`, `hyp_min=0.8096768`.
- `test_boundeddual_m3.py` 2 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_eb577857fc054ff78c00436e85457dd1`, collision `0.0723637`.
- Stage3 `Dec-04-2026_22-22-29`, hits `2,370`, gate B FAIL.
- Stage4 `audit_20261204T113423Z` PASS; R2 `r2:genrec/329/`.
