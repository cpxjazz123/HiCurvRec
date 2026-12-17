# MotifGraphSID v36 Euclidean Logit-Space Cross-View Consistency Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v29 ranking objective kept: sum at unit temperature of v3-exact full-catalog 9913 Euclidean CE (no self mask) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE.

## Mechanism Change
- Each single motif view projection is normalized to a unit direction (masked where invalid) via `ViewFusion.forward_with_views`.
- Full-catalog Euclidean logit-space stop-gradient consistency: teacher distribution = `softmax` of detached fused-view anchor logits against the detached candidate table over all 9913 items; student distribution = `softmax` of each normalized single motif view anchor against the same detached candidate table; no self mask; unit-weight mean KL over P4/K1,3/C4.
- Total loss: `CE_euclid + CE_prototype + 1.0 * mean_views KL(teacher || student_view)`. Candidate table acts only as a fixed probe within consistency, so gradients flow only into single-view projections; no new tunable hyperparameter.
- Target sha256 `540e5712...`, digest `2a1ac756...`; teacher train top10 0.1649, outer val top10 0.09884; target unit rank 15.31, mean pairwise cos 0.1319, norms in `[1-1.2e-7, 1+1.2e-7]`.

## Verification
- Test `test_euclidean_cross_view_consistency_detaches_teacher_and_candidate_table_and_trains_each_view_anchor`: fused and candidate-table gradients zero/none, each view gradient nonzero only on anchor rows.
- Test `test_euclidean_cross_view_consistency_dual_geometry_training_reduces_loss`: loss decreases; stats contract with `cross_view_consistency=True`, weight `1.0`, `cross_view_consistency_space="full_catalog_euclidean_logits"`, candidate table and unit norm preserved. Full v36 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
