# MotifGraphSID v24 Residual Hyperbolic Motif-View Fusion Target

## Base
- Restores v21 hyperbolic motif-view fusion: four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions `z_i^fused`, unit-initialized auxiliary candidate tangent table, full support catalog `9913`, events `24772`, dropped 0, seed 42.
- Adds a per-item additive residual adapter `r_i` (size 32, initialized 0): anchor tangent `u_i = z_i^fused + r_i` is used during the same self-excluded negative Lorentz hyperbolic-distance next-item ranking against the candidate tangent table, and natural-scale `u_i` is exported as fixed RQ-VAE readout target. Optimize ViewFusion cores with fusion weight decay `1e-4`, candidate table and residual adapter with `CANDIDATE_WEIGHT_DECAY=0.1`, AdamW lr `1e-3`, 500 epochs, batch 2048, seed 42. No new hyperparameters/tuning.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v24_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v24_hyperbolic.npz`
- target sha256: `ceae3a80348df508025b72898231515acaccb7fa6ebbf09928fb108978bde534`
- content digest: `ce67d1ca287c1bb56678a22cc4c5b80368500fec1bc53144acfede63773b94fa`
- base target reference: v3 sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`, digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922; events 24772, dropped 0, catalog 9913.
- ranking: initial 9.185577 -> final 5.456117; training top10 0.52907; outer-validation top10 0.09398 (top5 0.07181, top1 0.03281; above v21 val top10 0.09103, below v18 0.10424).
- parameters/geometry: residual norm mean 2.1040, p95 3.7286, max 4.5123; exported tangent norm mean 2.6737, min 1.0000, max 4.3434; effective rank 13.54 (restored from v21 6.36), top1 variance 0.2105, mean pairwise cos 0.00952.

## Tests
- TDD red tests `test_apply_fusion_additive_residual_adds_and_backprops` and `test_hyperbolic_view_fusion_with_additive_residual_reduces_loss_and_exports_adapter` failed AttributeError initially; after implementation they verify addition/gradients, residual adapter parameter/stat reporting, candidate table retention and natural-scale export. Full v24 suite run after hash binding; one formal Stage2/Stage3 run, no seed rerun or ablation.
