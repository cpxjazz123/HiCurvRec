# Issue #640 run log

- `FROZEN`; v2 copied from #638; fixed `kappa_space.py` mobius/exp/log and added inverse/round-trip tests.
- Target `results/research/issue640/wedge_learnkappa_v2_coords.npz` (bit-identical #501, sha `2b11bac6...`); kappa init 0.
- `test_kappa_space.py` 5 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_2f84478acf374c079c9478910ecfed6a`, collision `0.0307398`, final `kappa=0.00010064`.
- Stage3 `Dec-05-2026_13-41-28`, hits `2,433`, gate A FAIL.
- Stage4 `audit_20261205T025125Z` PASS; R2 `r2:genrec/341/`.
