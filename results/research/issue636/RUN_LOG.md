# Issue #636 run log

- `FROZEN`; candidate copied from archived #579 graphwedge; added `fusion.py`, gate, dual-head trainer wiring.
- Target `results/research/issue636/wedge_dualaxis_coords.npz`; `fusion_lambda=1.0`, `active_axes=curv_only`, target sha `c41e1cd7...`.
- `test_dualaxis.py` 3 passed (gate branches, dual loss/gradients, zero-weight); DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_8ee5076c823f4ff29e28ca8b3a72d4a9`, collision `0.0383995`.
- Stage3 `Dec-05-2026_12-20-00`, hits `2,482`, gate A PASS.
- Stage4 `audit_20261205T012955Z` PASS; R2 `r2:genrec/338/`.
