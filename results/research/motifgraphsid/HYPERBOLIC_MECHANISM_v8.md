# MotifGraphSID v8 Hyperbolic Query-Candidate Mechanism

## Base and change from v6/v7
- Frozen v3 fused motif coordinates `z_i` are reused as the query side (no motif-view recomputation and no shared item-tangent residual).
- Query tangent: `q_a = exp(log_query_scale) * z_a`, with learnable scalar `log_query_scale` initialized at 0 (scale 1).
- Candidate side: learned tangent table `e_c` (catalog 9913 items, Xavier init), candidate weight decay 0.1; query scale weight decay 1e-4.
- Hyperbolic model: curvature -1 Lorentz hyperboloid, `h = exp_0(tangent)`; score `logit(a,c) = -d_H(exp_0(q_a), exp_0(e_c))` via the stable float64 tangent distance form. Full-catalog cross entropy over 24,772 training events, 500 epochs, batch 2048, lr 1e-3, grad clip 1.0, seed 42. No self-exclusion is needed because query and candidate tables are separate (same protocol as v3 Euclidean ranking).
- After training, candidate hyperbolic coords are projected to the origin tangent space `u_c = log_0(exp_0(e_c)) = e_c`; valid items (v3 valid mask 9885/9922) receive fixed 32-d tangent target `u_i`; invalid rows zero. No canonical rescaling is applied (raw log_0 tangent as in abstract; v7 evidence showed canonical scaling lowered Stage3).

## v8 builder diagnostics
- Query scale learned to 7.695; candidate tangent norm mean 5.01, p95 8.29, max 8.31.
- Outer-validation ranking top10 0.07999 (diagnostic only).
- Target geometry: effective rank 2.072, top1 variance fraction 0.6918, mean pairwise cosine 0.0893 — severe direction concentration / low-rank collapse in the learned candidate tangent space. This is a recorded diagnostic; formal Stage2/Stage3 still run once as required for this candidate.
