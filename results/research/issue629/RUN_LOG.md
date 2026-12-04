# Issue #629 run log

- `FROZEN`; candidate copied from `_archive/TIGER_2018_graphwedge_riccisigned_v3_rq`.
- Target `results/research/issue629/wedge_rolescale_coords.npz`; decay `(Q25,Q50)`, sphere `(Q10,Q25)` (`1.0127/1.2551`).
- Implementation caught and fixed a wiring bug: `kernel_adjacency` default still used `_sigmas`; now uses `_positive_sigmas`, with a regression test comparing default vs explicit sharp bandwidth.
- `test_rolescale.py` 3 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_667815298e3d480593b51a6549919a6a`, collision `0.0400121`.
- Stage3 `Dec-04-2026_22-54-48`, hits `2,509`, gate A PASS.
- Stage4 `audit_20261204T120622Z` PASS; R2 `r2:genrec/331/`.
