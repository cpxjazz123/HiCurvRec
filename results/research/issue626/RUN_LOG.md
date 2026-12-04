# Issue #626 run log

- `FROZEN`; v2 copied from #624 candidate and patched `scale` removal.
- Target `results/research/issue626/wedge_boundeddual_v2_coords.npz`; `beta_decay=0.6374290586`, floor `0.3625709414`, `kernel_exp_scale=1.0`.
- Regression test `test_boundeddual.py`: 2 passed (shared-basis identity + gates/bounds); DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_84ad31bcf32e4ebfb6bd815e71536ba1`, collision `0.0316468`.
- Stage3 `Dec-04-2026_21-54-27`, hits `2,550`, gate A PASS.
- Stage4 `audit_20261204T110441Z` PASS; R2 `r2:genrec/327/`.
