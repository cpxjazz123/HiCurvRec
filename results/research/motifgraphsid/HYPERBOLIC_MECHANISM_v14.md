# MotifGraphSID v14 Disentangled Radial+Angular Hyperbolic Target

## Base
- Frozen v3 fused motif directions `z_i` (unit norm, 9885/9922 valid); v3 target hash/digest verified by builder.
- v14 separates angular residual `r_i` and radial depth `s_i` (log-radius), initialized `r_i=0, s_i=0` at v3 on the unit sphere; target exported as canonical mean-radius origin tangent. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v14_hyperbolic_rq`; trainer/model/config/losses unchanged except target and mechanism label.

## Mechanism
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog 9885 valid items; 38 invalid events dropped.
- Tangent `u_i = exp(s_i) * normalize(z_i + r_i)`. Rank next item by negative Lorentz distance `-d_L(exp_0(u_anchor), exp_0(u_candidate))`, self-excluded (`-1e9`), full-catalog cross-entropy. Optimize `r_i` (n×32) and `s_i` (n) jointly: AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42. No new hyperparameters tuned.
- Export origin tangent `u_i = rho_i * normalize(z_i + r_i)` (invalid zero), then `canonicalize_tangent_coords` to mean valid radius 1.0 (matches v3 target unit scale) preserving directions; linear RQ-VAE readout via Huber unchanged.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v14_hyperbolic.npz`
- target sha256: `35010861f02980958fdbfe8c6998d2eca7c80332ea7f246918035496375c20bf`
- content digest: `2d537bfdba124959d7713995282acd37cfbd5664f8ce7cb6718f999d1506b5d9`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: initial loss 9.034985 -> final 5.714293; training top10 0.42282; outer-validation top10 0.09873 (best hyperbolic teacher so far; v6 0.0925, v12 0.0830, v3 fusion 0.0988).
- learned parameters: residual norm mean 0.9759, p95 1.1915, max 1.3952; log_radius mean 1.7597, std 0.4116, max 2.6755; pre-scale tangent norm mean 6.3486, p95 10.653, max 14.519; canonical scale 0.157516.
- canonical geometry: norm mean 1.0, median 0.8099, p5 0.5542, p95 1.6780, min 0.1870, max 2.2870; effective rank 8.47 (lower than v12 25.68 due to angular residual collapse; similar to v6's 19.75 but lower); top1 variance 0.2875; mean pairwise cos 0.00631; pairwise hyperbolic distance mean 1.210, median 1.052, p95 2.043.

## Tests
- TDD red then green for `disentangled_hyperbolic_logits` (self-mask, both gradients, init matches v3 radial logits) and `train_hyperbolic_disentangled` (loss decrease, coords export, stats identity); full v14 suite run after hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
