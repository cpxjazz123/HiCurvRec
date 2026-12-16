# MotifGraphSID v23 Self-Ranked Hyperbolic Motif-View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions `z_i`, seed 42. No radial depth, no auxiliary candidate tangent table.
- Ranking uses the same `ViewFusion` fused coordinates as anchors and catalog candidates: logit `-d_L(exp_0(z_anchor), exp_0(z_candidate))` with self-exclusion (`NO_SELF_LOGIT=-1e9`) over the valid-only catalog (`9885` items with any valid motif view; `24734` events, `38` dropped). Optimize ViewFusion projections/scorers only with AdamW lr `1e-3`, fusion weight decay `1e-4`, 500 epochs, batch 2048, seed 42. No new hyperparameters/tuning.
- Export the same learned unit-norm fused origin tangent directions as fixed RQ-VAE readout target, aligning ranking geometry with readout geometry. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v23_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v23_hyperbolic.npz`
- target sha256: `9ed4936a4971a71096a572d46e974d1c1b78bed9e775fe8f87edc281ff53c19a`
- content digest: `36e10aba91a5aef08dda8ec8f3d3c74621665cf31c9a51954714778dfdd25941`
- base target reference: v3 sha256 `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`, digest `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922; events 24734, dropped 38, catalog 9885.
- ranking: initial 9.024633 -> final 8.750605 (weak decrease); training top10 0.07144; outer-validation top10 0.05950 (top5 0.05074, top1 0.01937).
- geometry: unit norm, mean pairwise cos 0.00855, effective rank 4.89, top1 variance fraction 0.3267. Self-ranking on the unit radius shell produced weak discrimination and low spectral rank versus v21 auxiliary candidate-table fusion.

## Tests
- TDD red tests `test_self_ranked_hyperbolic_view_fusion_logits_masks_self_and_backprops` and `test_self_ranked_hyperbolic_view_fusion_training_reduces_loss_without_candidate_table` failed AttributeError before implementation; full v23 suite passed after target hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
