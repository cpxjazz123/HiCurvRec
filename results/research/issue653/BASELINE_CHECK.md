# Issue #653 baseline identity

- Source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.
- R2 197 source hashes: 16/17 match. The only mismatch is `tests/test_graphm3.py` (R2 `77ce88c6…`, current `1eaf614a…`); production/training files match exactly. The test file changed in commit `1165c4ed2` and is not imported by training.
- Target `results/research/issue488/motif_tri_coords.npz` sha256 `25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1`, identical to #488.
- Inputs graph/train/items/metadata hashes are the frozen #488 values; no code or target was modified.
