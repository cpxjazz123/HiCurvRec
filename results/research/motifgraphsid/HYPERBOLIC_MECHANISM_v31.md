# MotifGraphSID v31 Tri-Prototype Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (target present in full and valid prototype catalogs; 38 dropped), unnormalized Xavier candidate table with weight decay 0.1.

## Objective
Sum at unit temperature of three ranking cross-entropies sharing the fused anchor:
- `CE(query @ candidate_table.T, target_full)` — v3-exact full-catalog Euclidean, no self mask; trains table and anchors.
- `CE(stop_gradient_prototype_hyperbolic_logits(fused_all, anchor, valid_catalog), target_proto)` — v29 angle-only Lorentz ranking against unit-norm fused prototypes (valid catalog 9885, self excluded).
- `CE(radial_prototype_hyperbolic_logits(query, candidate_table, full_catalog), target_full)` — v30 radial Lorentz ranking against detached candidate-table rows with learned norms (full catalog 9913, self excluded).

v29 is best hyperbolic (R@10 0.103544) with fused unit prototypes; v30 has best Stage2 collision (0.0350) and hierarchy overlap (0.06635) with table radial prototypes. v31 integrates both hyperbolic prototype spaces plus the v3 Euclidean objective with no new tunable hyperparameter. Target sha256 `4db01c65...`, digest `944e5fea...`; training top10 0.1777, outer val top10 0.09932, effective rank 15.85.

## Verification
- Tests: `test_tri_prototype_loss_combines_euclidean_fused_and_radial_table_terms` (sum of all three CE terms; anchor-only fused gradients; candidate gradients) and `test_tri_prototype_dual_geometry_training_reduces_loss` (loss decreases; tri-prototype stats contract; unit norm). Full v31 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
