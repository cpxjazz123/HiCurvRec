# MotifGraphSID v39 Dual Reverse Consensus Consistency Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v38 objective kept: v3-exact full-catalog 9913 Euclidean CE (no self mask) + valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE + unit-weight Euclidean reverse consensus KL (`teacher=mean single-view softmax`, `student=fused-view softmax`, detached candidate-table probe, fused anchor rows).

## Mechanism Change
- Add matched hyperbolic reverse consensus over valid prototype catalog: for each single motif view, compute self-excluded Lorentz prototype logits between view unit anchors and detached view unit prototypes, take the softmax distribution; teacher = detached mean of the three view distributions; student = fused-view hyperbolic prototype softmax against detached fused prototypes over the same valid catalog 9885; unit-weight KL(teacher || student) averaged over fused anchor rows; gradients flow only through fused anchors (teacher views/prototypes detached).
- Total loss: `CE_euclid + CE_prototype + 1.0 * KL_euclidean_reverse + 1.0 * KL_hyperbolic_reverse`. No new tunable hyperparameter.
- Target sha256 `631ed5e0...`, digest `2e15f386...`; teacher train top10 0.2589, outer val top10 0.09645; target unit rank 25.98, mean pairwise cos 0.0366, top1 variance 0.0732; norms in `[1-1.2e-7, 1+1.2e-7]`.

## Verification
- Test `test_reverse_consensus_hyperbolic_consistency_detaches_views_and_trains_fused_anchor_rows`: view gradients none/zero; fused gradient nonzero only on anchor rows.
- Test `test_dual_reverse_consensus_consistency_training_reduces_loss`: loss decreases; stats reports both Euclidean and hyperbolic reverse consensus spaces, weights 1.0, candidate table and unit norm preserved. Full v39 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
