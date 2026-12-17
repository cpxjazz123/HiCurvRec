# MotifGraphSID v25 Stop-Gradient Prototype Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; no auxiliary candidate table, no per-item residual.
- Stop-gradient prototype-aligned hyperbolic ranking: anchor tangent is fused anchor direction `z_anchor`; catalog prototypes are the current fused item directions detached (`z_cat.detach()`), scored by `-d_L(exp_0(z_anchor), exp_0(z_cat_proto))` with self-exclusion (`NO_SELF_LOGIT=-1e9`) over valid-only catalog (`9885` items, `24734` events, `38` dropped). Gradients flow only through anchor rows, not prototype rows. Optimize ViewFusion parameters only with AdamW lr `1e-3`, fusion weight decay `1e-4`, 500 epochs, batch 2048, seed 42. No new hyperparameters/tuning.
- Export fused unit-norm origin tangent directions as fixed RQ-VAE readout target. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v25_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v25_hyperbolic.npz`
- target sha256: `370403aaf0e9e1d8e7ab41aef454c8ce70e5bf67fafe13e3a60e42174447ea1f`
- content digest: `accb1e688ee3b665c8b761a9e912c6f2f7d3fa9e93207221c00492f25dd1d437`
- base target reference: v3 sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`, digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922; events 24734, dropped 38, catalog 9885.
- ranking: initial 9.026627 -> final 8.823248; training top10 0.06222; outer-validation top10 0.05192 (top5 0.04641, top1 0.01990).
- geometry: unit norm, mean pairwise cos 0.1632, effective rank 3.02, top1 variance 0.5193; stop-gradient prototypes further concentrated the fused coordinate spectrum vs v23 (4.89).

## Tests
- TDD red tests `test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor` and `test_stop_gradient_prototype_hyperbolic_view_fusion_training_reduces_loss` failed AttributeError initially; implementation verified detached prototype gradients (anchor rows nonzero, non-anchor rows zero) and training/stats. Full v25 suite run after hash binding; one formal Stage2/Stage3 run, no seed rerun or ablation.
