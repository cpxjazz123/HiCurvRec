# Issue #1160 report - v61 diffusion target revision

`V61_HYPOTHESIS.md` and `.json` now specify a curvature-weighted Laplacian heat
kernel applied to the frozen Phase-1 L3 target:

`w_e = exp(-eta*|kappa_e|)`

`eta = 0` when all curvatures are constant or their mean is zero; otherwise
`eta = 1/mean_e(|kappa_e|)`.

`L(kappa) = I - D^{-1/2} W D^{-1/2}`

`t = 1/lambda_max(L(0))` (or `t=0` for an empty graph), with `eigsh(...,
which='LM', tol=1e-10)`.

`H_t(kappa) = exp(-t L(kappa))`

`T_kappa = T0 + (H_t(kappa) - H_t(0)) T0`.

The heat kernel uses fixed `K=64` and tolerance `1e-10`. No additive curvature
term enters the L3 assignment cost; Sinkhorn and its cost matrix are
byte-identical. All-constant curvature is explicitly mapped to `eta=0`, making
the zero-flow case exact rather than a cancellation.

G1-G4 are retained: double-prefix freeze, Jaccard exposure, per-query dump
pre-authorization, and the `L1 hits < 11,604` falsifier. No training was run.
