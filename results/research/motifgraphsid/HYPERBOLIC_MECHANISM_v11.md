# MotifGraphSID v11 Radial-Only Hyperbolic Ranking

## Base
- Frozen v3 fused motif coordinates `z_i` (unit norm, 9885/9922 valid) provide fixed item directions; v3 target sha/digest verified by builder.
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog restricted to the 9885 valid-direction items (train drops 38/24772 events with invalid target direction; validation 24674 events).

## v11 single mechanism change
- Keep every item direction `z_i` fixed; learn only a scalar `log_radius_i` per item initialized 0 (`rho_i = exp(log_radius_i)`), tangent `u_i = rho_i * z_i`.
- Hyperbolic coordinate `h_i = exp_0(u_i)` on curvature -1 Lorentz hyperboloid.
- Next-item full-catalog ranking: `logit(a,c) = -d_H(h_a, h_c)` with anchor item self-column masked; 500 epochs, batch 2048, lr 1e-3, weight decay 0.1, grad clip 1.0, seed 42.
- Fixed RQ-VAE target: origin tangent projection `v_i = log_0(h_i) = u_i`; Stage2/Stage3 configs unchanged (4096/rank, global 16384, 1000 epochs, seed 42; Stage3 150 epochs, beam 20, deterministic).

## Builder diagnostics
- log_radius mean 1.175, std 0.730, range [-3.135, 2.129]; tangent norm mean 4.129, p95 8.337, min 0.0435, max 8.408.
- target effective rank 25.684 (preserves v3 rank 25.31), top1 variance 0.0699, mean pairwise cosine 0.0772.
- training top10 0.0970; outer-validation top10 0.0830; loss decreased 9.042 -> 8.113.
- Note: radial-only ranking ranking accuracy is lower than v3; formal Stage2/Stage3 still run once to test SID effect.
