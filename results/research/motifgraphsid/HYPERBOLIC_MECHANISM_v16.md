# MotifGraphSID v16 Additive Disentangled Natural-Scale Hyperbolic Target

## Base
- Frozen v3 unit motif-fused directions `z_i` (9885/9922 valid); v3 target hash/digest verified by builder.
- v16 keeps v14/v15 disentangled radial depth `s_i` and angular residual `r_i`, initialized `s_i=0, r_i=0` at v3, but removes per-item direction normalization: tangent `u_i = exp(s_i) * (z_i + r_i)`. Export origin tangent coords at natural learned scale (no canonical mean-radius rescaling). Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v16_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog 9885 valid items; 38 invalid events dropped.
- Full-catalog next-item cross-entropy with negative Lorentz distance on `exp_0(u_anchor), exp_0(u_candidate)`, self logits masked `-1e9`; optimize `r_i` (n×32) and `s_i` (n) jointly with AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42. No new hyperparameters.
- Export `u_i = exp(s_i)(z_i + r_i)` (invalid zero) at natural scale; linear RQ-VAE readout via Huber unchanged.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v16_hyperbolic.npz`
- target sha256: `93f7d2ad22a029a9c3ec36179e4dde0933cac995715a93e674d2d98ed03ad0ea`
- content digest: `ed4e557ae101787c01afd6369e099074c9154cb1e6010e7d9079f400c492ea81`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: initial 9.027916 -> final 5.758650; training top10 0.37928; outer-validation top10 0.10777 (best hyperbolic teacher so far, exceeding v3 fusion 0.0988); validation top5 0.08300, top1 0.03344.
- parameters/geometry: residual norm mean 2.2172, p95 3.7361, max 3.9870; log_radius mean 0.9587, std 0.4476, max 2.1896; tangent norm mean 7.4196, p5 4.1032, p95 12.8565, min 1.5880, max 15.0920; effective rank 18.25 (restored from v14/v15 8.47); top1 variance 0.1442; mean pairwise cos 0.0451; pairwise Lorentz distance mean 10.959, median 9.480, p95 17.789.

## Tests
- TDD red test `test_additive_disentangled_hyperbolic_logits_preserves_additive_vectors_and_gradients` initially failed AttributeError; implementation then passes both new logits and ranking tests. Full v16 suite run after hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
