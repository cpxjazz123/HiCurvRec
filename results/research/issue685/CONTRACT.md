# Issue #685 contract — BiSpectralProductCurvRQ (ffl)

## Mechanism

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; `model/layers.py`
  and `graphffl.py` remain byte-identical.
- `T0` is the frozen 32-d symmetric FFL target.
- `P = D^-1 W`; `R_out` = top-16 right singular vectors, `R_in` = top-16 left,
  `R = R_out ⊕ R_in`; deterministic sign.
- `c_out=0.5·tanh(theta_out)`, `c_in=0.5·tanh(theta_in)`, both init 0.
- `R_c = exp_{c_out}(R_out) ⊕ exp_{c_in}(R_in)` (product manifold).
- `alpha=clamp(theta_alpha,0,1)`, init 0 with straight-through boundary.
- `T = T0 + alpha·(R_c - T0)`; alpha=0 is exactly T0.
- No graph curvature in c_out/c_in.

## Decision

Active (`alpha>0` and at least one c≠0) and `>=2,334` -> pass; active below ->
negative; inactive -> invalid.
