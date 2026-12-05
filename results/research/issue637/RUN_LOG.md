# Issue #637 run log

- `FROZEN`; candidate copied from #631 m3 rolescale, restored the #579 m3 kernel, added the #636 gate/dual-head trainer wiring.
- Target `results/research/issue637/m3_dualaxis_coords.npz`; `fusion_lambda=0.0`, `active_axes=euc_only`, target sha `25cc820c...` (exactly #488).
- `test_dualaxis_m3.py` 2 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_218557b887eb4686a9a9a5e87f906293`, collision `0.0760935`.
- Stage3 `Dec-05-2026_12-47-31`, hits `2,315`, gate B FAIL.
- Stage4 `audit_20261205T015727Z` PASS; R2 `r2:genrec/339/`.
