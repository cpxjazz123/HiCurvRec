# MotifGraphSID v37 Unit-Normalized Per-View Projection Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v29 ranking objective kept with no auxiliary loss: sum at unit temperature of v3-exact full-catalog 9913 Euclidean CE (no self mask) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE.

## Mechanism Change
- After the per-view linear projection, each projection hidden is normalized to unit norm (masked to zero where the view is invalid) before the attention scorer and weighted fusion (`VIEW_PROJECTION_NORMALIZE=True`). Attention therefore operates on unit motif directions, and the fused vector is the spherical weighted mean of unit motif directions before final `FUSE_NORMALIZE`.
- All hyperparameters unchanged (`lr=0.001`, `weight_decay=0.0001`, candidate weight decay `0.1`, 500 epochs, batch 2048, seed 42); no consistency loss or extra term.
- Target sha256 `43b908b8...`, digest `28f669ab...`; teacher train top10 0.1807, outer val top10 0.10078; target unit rank 18.01, mean pairwise cos 0.1304, norms in `[1-1.8e-7, 1+1.2e-7]`.

## Verification
- Test `test_unit_view_projection_normalization_before_attention_and_fusion`: constructs expected fused output by normalizing each projection hidden before attention scoring and weighted fusion; mixed invalid-view mask; checks exact match and unit norm.
- Test `test_unit_view_fused_dual_geometry_training_reduces_loss`: loss decreases; stats includes `view_projection_normalization=True`; candidate table and unit norm preserved. Full v37 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
