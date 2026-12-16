# MotifGraphSID v6 Hyperbolic Mechanism Specification

## Fixed v3 base
- V3 target: `results/research/motifgraphsid/motifgraphsid_target_v3.npz`
  - sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
  - digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- V3 valid coverage: 9885 / 9922 items, unit-norm fused motif coordinates `z_i` in R^32.
- All training/ranking inputs, events (24,772), catalog (9913), seed 42 and baseline Stage2/Stage3 recipe remain fixed.

## Hyperbolic extension
For each item i, start from the fixed v3 fused tangent coordinate `z_i` and learn a tangent residual `r_i` (`r_i = 0` at initialization):

`u_i = z_i + r_i`  (tangent vector at the origin of the Lorentz hyperboloid H^32 with curvature -1)

The hyperbolic coordinate is `h_i = exp_0(u_i) = (cosh ||u_i||, sinh ||u_i|| * u_i / ||u_i||)`.
Next-item ranking for an anchor item a against catalog candidate c uses negative hyperbolic distance:

`logit(a, c) = -d_H(h_a, h_c)`

with anchor item excluded from its own candidate column (standard next-item self-exclusion), and full-catalog cross entropy over the same 24,772 held-out training events (500 epochs, batch 2048, lr 1e-3, residual weight decay 0.1, gradient clip 1.0). Curvature is fixed at 1 (no tuning).

Stable distance form used in code for tangent vectors u, v:
`d_H(exp_0(u), exp_0(v)) = 2 asinh( sqrt( sinh^2((||u||-||v||)/2) + 0.5 sinh||u|| sinh||v|| (1 - cos(u,v)) ) )`.

## Frozen target for RQ-VAE
After hyperbolic ranking training, the learned hyperbolic coords are projected back to the origin tangent space:

`v_i = log_0(h_i)` (= `u_i` up to numerical roundoff).

For the 9885 v3-valid items, the fixed 32-d tangent vectors `v_i` supervise the RQ-VAE cumulative hard-quantized vector through the same linear readout `g` and Huber loss (`lambda=0.05`, `delta=1.0`) as v3. Invalid rows remain zero and are masked out. Unlike v3, tangent vectors are not constrained to unit norm; the radial tangent norm is part of the learned hyperbolic hierarchy signal.

## Validation / diagnostics
- Builder records outer-validation ranking top-1/5/10 on `valid.parquet` using catalog-filtered events (self-excluded, matching training definition).
- Builder records tangent norm quantiles, effective rank, hyperboloid time/radius quantiles, exp/log round-trip and manifold constraint errors.
- No test labels are used for fitting or hyperparameter selection; only outer validation ranking is reported as diagnostic.
