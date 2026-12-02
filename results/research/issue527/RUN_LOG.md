# Issue #527 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_isocurv_rq`.

- Prefix-curved L1/L2, exact pullback, Euclidean L3 + native Sinkhorn, native decoder.
- Latent recalibration at epochs 525..975 step 25 in eval mode, rank 0 + broadcast;
  target scale frozen at epoch 500.
- `gamma` uses a 1024-point midpoint quadrature on the frozen radius distribution
  (the 64-point record grid biases the heavy tail by ~2.1% at c=0.4).

## Engineering fault in run stage2_246ecf7314034382a3cbba08bb24789a
Training stopped at epoch 521-522 with `ValueError: Cannot center a constant distance matrix`
in the L3 Sinkhorn path. Root cause: `psi` evaluated `sinh(a*rho)` on the unbounded domain
even when the rho>3 linear branch was selected; extreme radii overflowed to inf and the
zero-weighted backward produced NaN, poisoning the codebooks. Fix: clamp the sinh argument
to `RHO_CAP` (the cap branch is linear) and add an extreme-radius gradient regression test.
The dispatch is superseded and is not a formal run.
