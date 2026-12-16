# MotifGraphSID v10 Joint Hyperbolic Motif-Fusion Mechanism

## Base
- Reuses v3 prefix graph, P4/K1,3/C4 induced motif edge weights, diffusion `H_m = OffDiag(S_m + 0.5 S_m^2)`, rank-32 truncated SVD views, and masked-attention `ViewFusion`.
- Motif views recomputed deterministically from the frozen prefix graph: P4 nonempty 9885, K1,3 9883, C4 9416, context items 9885/9922; prefix edges 95,175.

## v10 single mechanism change
- Jointly trains the three view projections, per-view scorers/attention and a learned hyperbolic candidate table (9913 catalog, Xavier init) under negative Lorentz hyperbolic distance next-item ranking.
- Query tangent: `q_a = exp(log_query_scale) * fused_motif_coords[a]` (learnable scalar, init 0/scale 1); candidate tangent: learned `e_c`; score `-d_H(exp_0(q_a), exp_0(e_c))` over the full catalog, same 24,772 events, 500 epochs, batch 2048, lr 1e-3, fusion/scale weight decay 1e-4, candidate weight decay 0.1, clip 1.0, seed 42.
- Export fixed target: candidate hyperbolic origin projection `v_c = log_0(exp_0(e_c)) = e_c` for the 9885 v3-valid items; invalid rows zero. Train RQ-VAE readout exactly as v3/v6 (`lambda=0.05`, Huber delta=1.0, baseline Stage2/Stage3 configs).

## Builder diagnostics
- query_scale=7.6505; training top10 0.2410; outer-validation top10 0.09443.
- tangent norm mean 4.512, p95 7.869, max 7.990; effective rank 3.433 (v3 25.31, v6/v7 19.75, v8 2.07, v9 5.52); top1 variance fraction 0.510; mean pairwise cos 0.249.
- Formal Stage2/Stage3 run once for definitive test; low effective rank remains a recorded risk.
