# Issue #635 run log

- `FROZEN`; candidate copied from archived #579 graphwedge; added `procrustes.py` and fused build_target.
- Target `results/research/issue635/wedge_procrustescurv_coords.npz`; `fusion_lambda=1.0`, `ortho_err=2.66e-15`, `cos 0.0652 -> 0.5329`, valid `9,913`.
- `test_procrustescurv.py` 3 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_5af45e4f0437492795ae1b8c336d7926`, collision `0.0409192`.
- Stage3 `Dec-05-2026_00-58-28`, hits `2,473`, gate A FAIL.
- Stage4 `audit_20261204T140903Z` PASS; R2 `r2:genrec/336/`.
