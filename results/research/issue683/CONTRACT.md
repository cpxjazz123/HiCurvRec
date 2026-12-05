# Issue #683 contract — DirectedCurvCorrectionRQ (ffl)

## Mechanism

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`.
- `T0`: frozen 32-d symmetric FFL diffusion target, unchanged.
- Directed embedding `R`: row-normalised forward FFL `W`, top-32 right singular
  vectors of `D^-1 W`; deterministic SVD sign; no graph curvature.
- `c = 0.5·tanh(theta_c)`, `theta_c=0` -> Euclidean.
- `R_c = exp_0^c(R)` on the constant-curvature manifold.
- `alpha = clamp(theta_alpha,0,1)`, `theta_alpha=0`; straight-through gradient
  at the boundary keeps alpha trainable.
- `T = T0 + alpha·(R_c - T0)`; alpha=0 gives exactly T0.
- VQ (`model/layers.py`) and `graphffl.py` are byte-identical to the baseline.

## Activation / data

- Stage2 logs alpha, c, their gradients; final values are written to
  `graphcoord_summary.json`; alpha0 target equality is recorded.
- Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42.
- Stage3 four ranks, 150 epochs, seed 42, beam 20, same-run trace.
- Stage4 PASS and R2 mandatory.

## Decision

Mechanism active (`alpha>0` or `c≠0`) and `S(ffl) >= 2,334` -> pass; active but
below -> negative record and continue ffl iteration; inactive -> invalid.
