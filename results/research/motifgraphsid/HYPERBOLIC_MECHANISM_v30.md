# MotifGraphSID v30 Radial-Prototype Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,772 events (v3 exact, 0 dropped), unnormalized Xavier candidate table with separate weight decay 0.1, no self mask on Euclidean expert.

## Objective
Sum at unit temperature of two full-catalog ranking cross-entropies sharing the learned candidate table:
- `CE(query @ candidate_table.T, target)` — v3-exact Euclidean ranking, trains the table and fused anchors.
- `CE(Lorentz(query, candidate_table.detach()), target)` — hyperbolic ranking against detached candidate-table rows whose learned unnormalized norms provide a radial coordinate; self logit masked; gradients flow only into fused anchors (candidate table strictly detached).

v29 showed hyperbolic prototypes on the unit-norm fused shell are angle-only (radial term zero). v30 activates the hyperbolic radial dimension via the learned candidate norms while keeping the v3 Euclidean signal. Target sha256 `0045f4d4...`, digest `b24a2776...`; training top10 0.2221 (near v3 0.2269), outer val top10 0.09977, effective rank 22.62, mean pairwise cos 0.1064.

## Verification
- Tests: `test_radial_prototype_hyperbolic_logits_detaches_table_prototypes` (exact Lorentz against detached rows; non-unit norms; anchor-only fused gradients; `candidates.grad is None`) and `test_radial_prototype_dual_geometry_training_reduces_loss` (loss decreases; radial-prototype stats contract; unit norm). Full v30 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
