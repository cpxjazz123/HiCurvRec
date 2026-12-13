Issue #1160 completed. The v61 hypothesis now uses an L3 curvature-diffusion
target, not a selection-distance addend: `T_kappa = T0 + (H_t(kappa) -
H_t(0))T0` with `w_e = exp(-eta|kappa_e|)`, `eta` closed-form, `t =
1/lambda_max(L(0))`, and fixed `K=64`/`1e-10`. Sinkhorn is unchanged.

The synthetic zero-flow check passes all three anchors (`eta=0`, all-zero
curvature, all-constant curvature) with `array_equal=true` and max diff `0.0`.
G1-G4 are retained. No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank,
or tuning was performed.
