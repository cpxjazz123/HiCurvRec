# Issue #527 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_isocurv_rq`.

- Prefix-curved L1/L2, exact pullback, Euclidean L3 + native Sinkhorn, native decoder.
- Latent recalibration at epochs 525..975 step 25 in eval mode, rank 0 + broadcast;
  target scale frozen at epoch 500.
- `gamma` uses a 1024-point midpoint quadrature on the frozen radius distribution
  (the 64-point record grid biases the heavy tail by ~2.1% at c=0.4).
