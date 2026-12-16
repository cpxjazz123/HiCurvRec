# MotifGraphSID v9 Fixed-Radius Hyperbolic Shell Mechanism

## Change from v8
- Frozen v3 fused motif coords remain query side; removed learnable query radial scale.
- L2-normalize both query and learned candidate tangent vectors to unit radius (`SHELL_RADIUS=1.0`) before Lorentz `exp_0` at curvature -1.
- Score next-item full catalog by negative Lorentz distance on the unit hyperbolic shell (`-d_H(exp_0(q_hat), exp_0(e_hat))`), same 24,772 events, 500 epochs, batch 2048, lr 1e-3, candidate weight decay 0.1, seed 42, grad clip 1.0.
- Export candidate origin tangent unit directions `v_i = log_0(exp_0(e_i / ||e_i||))` (unit norm) as fixed RQ-VAE target; no canonical rescale needed.
- Rationale: v8 collapsed to effective rank 2.07 due radial freedom + query scale; fixed shell removes radial collapse and keeps pure angular hyperbolic ranking.

## v9 builder diagnostics
- Initial loss 9.135 -> final 8.532; training top10 0.3544; outer-validation top10 0.0489.
- Target tangent norm all 1.0; target effective rank 5.523, top1 variance fraction 0.4070, mean pairwise cosine 0.00223.
- Low-rank concentration remained (better than v8 2.07, far below v3 25.31); formal Stage2/Stage3 run once for definitive test.
