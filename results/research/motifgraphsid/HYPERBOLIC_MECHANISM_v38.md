# MotifGraphSID v38 Reverse Consensus Consistency Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v29 ranking objective kept with no alteration: sum at unit temperature of v3-exact full-catalog 9913 Euclidean CE (no self mask) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE.

## Mechanism Change
- Each single motif view projection hidden is exposed as a unit direction (masked invalid) via `ViewFusion.forward_with_views`.
- Reverse consensus consistency in full-catalog Euclidean logit space: teacher distribution = detached mean of the three single-view `softmax(view_anchor @ candidate_table.T)` distributions over all 9913 items; student distribution = `softmax(fused_anchor @ candidate_table.T)` over the same catalog; candidate table detached as probe; unit-weight KL(teacher || student) averaged only over fused anchor rows. Individual views are not pulled toward fused (teacher detached), so attention learns to match view consensus.
- Total loss: `CE_euclid + CE_prototype + 1.0 * KL(teacher || student)`. No new tunable hyperparameter.
- Target sha256 `65e60300...`, digest `d9275053...`; teacher train top10 0.2572 (high train fit), outer val top10 0.09584; target unit rank 25.92, mean pairwise cos 0.0366, norms in `[1-1.2e-7, 1+1.2e-7]`.

## Verification
- Test `test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows`: view and candidate-table gradients zero/none; fused gradients only on anchor rows and nonzero.
- Test `test_reverse_consensus_consistency_training_reduces_loss`: loss decreases; stats contract with `reverse_consensus_consistency=True`, weight `1.0`, space `full_catalog_euclidean_logits`, candidate table and unit norm preserved. Full v38 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
