# Issue #1080 verdict - COMPLETE

- v34 copied from the Euclidean k64 baseline; model 4/4 unchanged.
- Pure-manifold `K_geo` and weighted diffusion target ported; no v26 or graph curvature.
- Epochs 1-499: L3 loss not computed, no L3 codebook gradient. Epochs 500-1000: L3 loss and gradient active.
- `g=0` and `c=0` are bitwise Phase-1 with `target_digest == frozen_digest`; ON differs.
- 80 candidate tests pass; no training.
