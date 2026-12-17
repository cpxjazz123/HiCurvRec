# MotifGraphSID v35 Cross-View Stop-Gradient Consistency Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v29 ranking objective kept: sum at unit temperature of v3-exact full-catalog 9913 Euclidean CE (no self mask) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE.

## Mechanism Change
- Each single motif view projection is normalized to a unit direction (masked where invalid) and exposed alongside the fused output via `ViewFusion.forward_with_views`.
- A stop-gradient teacher distribution is computed from the detached fused-view directions over the valid prototype catalog (`softmax` of self-excluded Lorentz logits). Each single motif view (P4, K1,3, C4) is trained with KL consistency to this teacher distribution, averaged over the three views.
- Total loss: `CE_euclid + CE_prototype + 1.0 * mean_views KL(teacher || student_view)`. Weight fixed to 1.0 by unit-temperature equal-term convention, no new tunable hyperparameter.
- Target sha256 `9aad6e31...`, digest `d97ed28e...`; teacher train top10 0.1816, outer val top10 0.10030; target unit rank 18.38, mean pairwise cos 0.1260, norms in `[1-1.2e-7, 1+1.2e-7]`.
- Note: consistency increases target-build runtime (~19.3 min vs ~6 min) because per-view prototype logits are computed over the full valid catalog per batch.

## Verification
- Test `test_cross_view_stop_gradient_consistency_detaches_teacher_and_trains_each_view_anchor`: teacher fused gradient zero, each view gradient only on anchor rows and nonzero.
- Test `test_cross_view_consistency_dual_geometry_training_reduces_loss`: loss decreases; stats contract with `cross_view_consistency=True`, weight `1.0`, candidate table and unit norm preserved. Full v35 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
