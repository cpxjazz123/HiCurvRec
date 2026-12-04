# Issue #597 contract — ConformalPTRQ

Mode `FROZEN`. Two independent trees reuse the `#579` signed-Ricci target. The only model change is
a volume-preserving conformal parallel-transport residual path in `RQLayer`; the frozen baseline,
`tools/`, `assets/` and the target generator are untouched.

## Mechanism
Four learnable block curvatures `c=0.8*tanh(raw_c)` initialized from the calibration. For L1→L2 and
L2→L3, the detached prefix gives `lambda_k = 1/(1+c_k*rho_k)`, normalized by a running RMS so
`E[hat(lambda)^2]=1`; the scaled residual enters the frozen Euclidean VQ and the code is divided
back before updating the residual. `c=0` gives `hat(lambda)=1`.

## Predictions / gates
- A `graphwedge` ≥ 2,481; B `graphm3` ≥ 2,468 only after A passes.
- Zero curvature is numerically the Euclidean baseline; volume conservation holds; eval is
  batch-size independent; raw curvature receives non-zero gradient.
