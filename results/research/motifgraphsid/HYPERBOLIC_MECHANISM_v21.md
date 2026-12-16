# MotifGraphSID v21 Hyperbolic Motif-View Fusion Target

## Base
- Frozen v3 motif-fusion setup: four motif diffusion operators (P4, K1,3, C4 with `SECOND_ORDER`), per-view truncated SVD coordinates (`VIEW_DIM=32`), per-item masked attention view fusion (`ViewFusion`), full training support (catalog `9913`, `24772` events, 0 dropped), seed 42. Views/fusion outputs are unit norm under `VIEW_NORMALIZE=True` and `FUSE_NORMALIZE=True`.
- v21 changes the fusion-training objective from v3's Euclidean dot-product candidate-table CE to direct Lorentz hyperbolic next-item ranking: fused anchor directions and a learned candidate tangent table are compared by negative Lorentz hyperbolic distance (`-d_L(exp_0(u_anchor), exp_0(u_candidate))`) with self-exclusion (`NO_SELF_LOGIT=-1e9`). Candidate tangent rows are initialized unit norm to match the fused anchor tangent scale (xavier rows normalized at init; no new hyperparameter). Candidate weight decay remains `CANDIDATE_WEIGHT_DECAY=0.1`, fusion weight decay `1e-4`, AdamW lr `1e-3`, 500 epochs, batch 2048.
- Export learned fused unit-norm origin tangent directions as fixed RQ-VAE readout target. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v21_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v21_hyperbolic.npz`
- target sha256: `0bebac983ef8fdf3f768fce9a0ac3c6c431d61751af41db7fb438557c1361b59`
- content digest: `74c7691954a8d784111e2b61633da6ff2594df1e332cf3305e5a9e86444b2ecb`
- base target reference: v3 target sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`, digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (context_items with any valid motif view); events 24772, dropped 0, catalog 9913.
- ranking: initial loss 9.186324 -> final 7.615073; training top10 0.13120; outer-validation top10 0.09103 (top5 0.07100, top1 0.03188); lower training ranking accuracy than v3 Euclidean fusion (initial 9.189 -> final 6.145, training top10 0.2269).
- geometry: unit norm (mean 1.0000, min/max ~1.0), mean pairwise cos 0.00534, effective rank 6.36 (v3 25.31), top1 variance fraction 0.3104. The hyperbolic-fusion optimization produced a more anisotropic/near-collapsed fused coordinate spectrum than v3 Euclidean fusion; formal Stage2/Stage3 run once to test downstream effect.

## Tests
- TDD red test `test_hyperbolic_view_fusion_logits_uses_lorentz_distance_and_self_masks` initially failed AttributeError; after implementation logits helper (Lorentz negative distance, self-mask, gradients to anchors and candidates) and `test_hyperbolic_view_fusion_training_reduces_loss_and_exports_unit_coords` pass. Full v21 suite run after target hash binding; one formal Stage2/Stage3 run, no seed rerun or ablation.
