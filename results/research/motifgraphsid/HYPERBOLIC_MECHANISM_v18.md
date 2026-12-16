# MotifGraphSID v18 Radial-Base Additive Hyperbolic Target

## Base
- Frozen v3 unit motif-fused directions `z_i` (9885/9922 valid); v3 target hash/digest verified by builder.
- v18 separates radial depth `s_i` so it scales only the motif base, with an additive angular residual `r_i`: tangent `u_i = exp(s_i) * z_i + r_i`, initialized `s_i=0, r_i=0` at v3. Export natural-scale origin tangent coords (no canonical rescaling). Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v18_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog 9885 valid items; 38 invalid events dropped.
- Full-catalog next-item cross-entropy with negative Lorentz distance on `exp_0(u_anchor), exp_0(u_candidate)`, self logits masked `-1e9`; optimize `r_i` (n×32) and `s_i` (n) jointly with AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42. No new hyperparameters.
- Export `u_i = exp(s_i) z_i + r_i` (invalid zero) at natural scale; linear RQ-VAE readout via Huber unchanged.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v18_hyperbolic.npz`
- target sha256: `fd666e90ed1cd4829395a8b5c6adaa9a9003eeb2153d8cb3614917d8416ccd05`
- content digest: `9e5deaa1b387b81e6088fd47c8b443d7a57edbdce401ceff193e6f9e036d6ad8`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: initial 9.027927 -> final 6.199142; training top10 0.36136; outer-validation top10 0.10424 (top5 0.07887, top1 0.03518).
- parameters/geometry: residual norm mean 3.8346, p95 5.6590, max 6.8480; log_radius mean 0.5449, std 0.5035, min -0.5607, max 1.8040; tangent norm mean 5.1189, p5 3.1244, median 4.4119, p95 10.4544, min 1.0237, max 10.6237; effective rank 20.27; top1 variance 0.1242; mean pairwise cos 0.0518; pairwise hyperbolic distance mean 7.545, median 7.065, p95 13.632.

## Tests
- TDD red test `test_radial_base_additive_hyperbolic_logits_scales_base_only_and_backprops` initially failed AttributeError; after implementation two new tests pass. Full v18 suite run after hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
