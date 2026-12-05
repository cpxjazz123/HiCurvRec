# Issue #642 run log

- `FROZEN`; candidate copied from `graphcoord/TIGER_2018_graphwedge_rq`; added `product_manifold.py`, quantizer geodesic selection in `model/layers.py`, and learnable `alpha_minus/alpha_plus` in the trainer.
- Target `results/research/issue642/wedge_prodcurv_coords.npz` (bit-identical #501, sha `2b11bac6...`); initial curvatures ~1.56e-4.
- `test_product_manifold.py` 4 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_cbd65dbd21af4ac4b963599c42ab5896`, collision `0.0312437`, final `c_minus=0.00062396`, `c_plus=0.00054171`.
- Stage3 `Dec-05-2026_14-06-34`, hits `2,470`, gate A FAIL.
- Stage4 `audit_20261205T031626Z` PASS; R2 `r2:genrec/342/`.
