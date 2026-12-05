# Issue #638 run log

- `FROZEN`; candidate copied from `graphcoord/TIGER_2018_graphwedge_rq`; added `kappa_space.py` and learnable `theta_kappa` in the trainer.
- Target `results/research/issue638/wedge_learnkappa_coords.npz` (bit-identical #501, sha `2b11bac6...`); kappa init 0.
- `test_kappa_space.py` 3 passed (kappa=0 exact, branch finiteness, theta gradient); DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_089dd2bd7b0547bcb15e631b0bef6d93`, collision `0.0476718`, final `kappa=0.00265405`.
- Stage3 `Dec-05-2026_13-14-22`, hits `2,344`, gate A FAIL.
- Stage4 `audit_20261205T022342Z` PASS; R2 `r2:genrec/340/`.
