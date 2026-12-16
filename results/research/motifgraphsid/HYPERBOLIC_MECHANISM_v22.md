# MotifGraphSID v22 Radial-Depth Hyperbolic Motif-View Fusion Target

## Base
- Frozen v21 hyperbolic motif-view fusion: four motif diffusion views (P4, K1,3, C4), truncated SVD view coordinates (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions `z_i`, full support catalog `9913`, events `24772`, dropped 0, seed 42.
- v22 adds a learned per-item log-radius `s_i` (initialized `0`) to the fused direction: anchor tangent `u_i = exp(s_i) z_i` is used during the same self-excluded negative Lorentz hyperbolic-distance next-item ranking against the unit-initialized candidate tangent table, and the natural-scale tangent `u_i` is exported as fixed RQ-VAE readout target. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v22_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Ranking objective identical to v21 except anchor tangent scaled by `exp(s_i)`: full-catalog cross-entropy on `-d_L(exp_0(u_anchor), exp_0(u_candidate))` with self logits masked `-1e9`; optimize fusion projections/scorers plus per-item `s_i` jointly with AdamW lr 1e-3, fusion weight decay 1e-4 (candidate table weight decay 0.1), 500 epochs, batch 2048, seed 42. No new hyperparameters/tuning; `s_i` initialized zero preserves v21 initialization.
- Export `u_i = exp(s_i) z_i` (invalid rows zero) at natural scale (no canonical rescaling); linear RQ-VAE readout via Huber unchanged. Helper `scale_hyperbolic_fusion_radial(fused_directions, log_radius)` implements the radial scaling; `ViewFusion` still returns unit directions and the radial parameter is attached as `fusion.radial_log_radius`.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v22_hyperbolic.npz`
- target sha256: `66ad00d36b2dd4344865eb87d4b71e86b72011cf9215b6eadac8823dd4351a6c`
- content digest: `e4297904d32bb1427757ad0c2972571ae7e01eb662543190d87c0f46cbc83444`
- base target reference: v3 target sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`, digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (context_items with any valid motif view); events 24772, dropped 0, catalog 9913.
- ranking: initial loss 9.186303 -> final 6.723701; training top10 0.28427 (vs v21 0.13120); outer-validation top1 0.03212, top5 0.06963, top10 0.08945 (lower than v21 0.09103 on validation despite much lower training loss, indicating radial-depth overfitting to training anchors).
- parameters/geometry: learned `log_radius` mean 0.4941, std 0.9318, min -2.4625, max 2.0972; exported tangent norm mean 2.3479, min 0.0852, max 8.1431; effective rank 4.89 (further collapse from v21 6.36, v3 25.31); top1 variance 0.3892; mean pairwise cos 0.0121.

## Tests
- TDD red test `test_scale_hyperbolic_fusion_radial_depth_scales_directions_and_backprops` initially failed AttributeError; after implementation it and `test_hyperbolic_view_fusion_with_radial_depth_reduces_loss_and_exports_radii` pass (scaling formula, gradients to directions and log_radius, fusion unit directions preserved, radial parameter/stat reporting). Full v22 suite run after target hash binding; one formal Stage2/Stage3 run, no seed rerun or ablation.
