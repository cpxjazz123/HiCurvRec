# MotifGraphSID v32 Radial-Modulated Fused Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), valid fusion prototype catalog 9885, 24,734 events (38 dropped), unnormalized Xavier candidate table weight decay 0.1.

## Objective
Sum at unit temperature of two cross-entropies:
- `CE(query @ candidate_table.T, target_full)` — v3-exact full-catalog Euclidean, no self mask; trains table and fused anchors.
- `CE(Lorentz(anchor_scaled, prototype_scaled), target_proto)` — valid-catalog self-excluded Lorentz ranking where both fused anchor directions and detached fused prototypes are scaled by detached per-item radii from candidate-table row norms (learned by Euclidean term). Radii/table stop-gradient; fused anchor gradients only.

v29 is best hyperbolic (R@10 0.103544) with unit fused prototypes (zero radial term). v32 activates the hyperbolic radial coordinate by modulating fused geometry with learned Euclidean table norms without changing the exported unit target. Target sha256 `2ccf2792...`, digest `edd8509f...`; training top10 0.1496, outer val top10 0.09884, effective rank 10.45, mean pairwise cos 0.1996 (more collapsed than v29).

## Verification
- Tests: `test_radial_modulated_fused_logits_scales_by_detached_table_norms` (exact scaled Lorentz logits against detached prototypes; anchor-only fused gradients; candidate grad None) and `test_radial_modulated_fused_dual_geometry_training_reduces_loss` (loss decreases; radial-modulated stats contract; unit norm). Full v32 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
