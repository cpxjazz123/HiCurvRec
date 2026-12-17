# MotifGraphSID v26 Dual-Prototype Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Candidate table (`nn.Embedding(catalog, FUSION_DIM)`, Xavier init normalized, weight decay `0.1`) restored from v21; stop-gradient fused-prototype ranking restored from v25.
- Valid-only catalog 9885 (items with at least one valid view), 24,734 events after dropping 38 anchors whose target is outside the valid catalog.

## Objective
For each batch anchor `a` and target `t`, self-excluded Lorentz negative-distance logits are computed two ways:
- `L_table`: fused anchor tangent vs candidate table row (candidate gradient enabled).
- `L_proto`: fused anchor tangent vs detached fused catalog prototypes (`fused.detach()[catalog]`), gradients only through anchor rows.

Loss is the equal-weight average `0.5 * (CE(L_table, t) + CE(L_proto, t))`, no new tunable hyperparameter. Both terms share the same catalog and self mask.

## Expected Role
Candidate table supplies discriminative prototypes (v21 best hyperbolic R@10 0.10104); stop-gradient fused prototypes keep fused geometry aligned (v25 hierarchy order holds, Stage3 rebounded above v22-v24) without per-item overfit. Target values: sha256 `0af9998d...`, digest `ad8ebd57...`; teacher outer val top10 0.09370 > v21 0.09103; target effective rank 4.42, mean pairwise cos 0.0396.

## Verification
- Tests: `test_dual_prototype_hyperbolic_logits_combines_table_and_stopgrad_prototypes` (exact 0.5 average; candidate grad nonzero; fused gradient only on anchor rows) and `test_dual_prototype_hyperbolic_view_fusion_training_reduces_loss` (loss decreases; stats dual contract; unit norm). Full v26 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
