# MotifGraphSID v7 Canonical Hyperbolic Tangent Mechanism

## Inherited from v6 / fixed v3 base
- Base target: frozen v3 fused motif coordinates `z_i` in R^32 (`motifgraphsid_target_v3.npz`, coverage 9885/9922).
- Learn per-item tangent residual `r_i` (zero init), `u_i = z_i + r_i`.
- Hyperbolic model: curvature -1 Lorentz hyperboloid, `h_i = exp_0(u_i)`.
- Next-item ranking uses negative hyperbolic distance `-d_H(h_a, h_c)` with full catalog (9913) and anchor self-exclusion; same 24,772 events, 500 epochs, batch 2048, lr 1e-3, residual weight decay 0.1, seed 42.
- Stable `float64` tangent-distance form:
  `d_H = 2 asinh(sqrt(sinh^2((||u||-||v||)/2) + 0.5 sinh||u|| sinh||v|| (1-cos(u,v))))`.

## v7 single change: canonical tangent scale
- After ranking, project hyperbolic coords back at origin: `u_i = log_0(h_i)`.
- Compute `mu = mean_{i in valid} ||u_i||_2` on the 9885 valid items.
- Scale the fixed tangent target: `v_i = u_i / mu` for valid items; invalid rows stay zero.
- Rationale: v6 retained radial hierarchy but had mean target norm 4.77 and max 9.15, causing Huber audit loss 0.207 and SID effective rank 6.59 while all four Stage3 metrics regressed vs v3. Dividing by `mu` preserves all pairwise radius ratios and directions (hyperbolic hierarchy) while restoring the v3 unit-mean target scale so the Huber readout (lambda=0.05, delta=1.0) is not dominated by global magnitude.
- Deterministic, non-tuned normalization: `mu` is computed from the learned valid target itself (v7 builder reports `mu=4.770174369200981`); no test labels or hyperparameter search are used.

## Frozen target identity
- Target path: `results/research/motifgraphsid/motifgraphsid_target_v7_hyperbolic.npz`
- Target sha256 / digest are bound in the candidate module; target stores `target_space="hyperbolic_tangent_canonical"` and `canonical_tangent_scale=mu`.
- Target properties after scaling: mean tangent norm 1.0, min 0.213, max 1.918, p95 1.885, effective rank 19.75, mean pairwise cosine 0.0306; outer-validation ranking top10 0.09253 (diagnostic only).
