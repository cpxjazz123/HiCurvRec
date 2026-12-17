# MotifGraphSID v29 v3-Faithful Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Euclidean expert: full catalog 9913 (v3 exact catalog from train targets + last histories), unnormalized Xavier candidate table, no self mask, separate weight decay 0.1.
- Hyperbolic expert: valid fusion catalog 9885 (items with at least one valid view), stop-gradient fused prototypes, self-excluded Lorentz distance.

## Objective
Sum at unit temperature of two independent ranking cross-entropies:
- `CE(query @ candidate_table.T, target_full)` over full catalog 9913 (v3-faithful, self included as distractor).
- `CE(stop_gradient_prototype_hyperbolic_logits, target_proto)` over valid catalog 9885 (self excluded).
- 24,734 events retained (anchors valid and target present in both catalogs; 38 dropped from 24,772).

v28 PoE (same valid catalog 9885, sum of logits) is new best hyperbolic R@10 0.102535 but still 0.157pp below v3; v3's Euclidean objective uses full 9913 catalog with no self mask and reaches training top10 0.2269. v29 tests whether restoring that exact Euclidean objective plus a separate hyperbolic curvature ranking adds value. Target sha256 `77805c5d...`, digest `1b664f7a...`; training top10 0.1800, outer validation top10 0.10074 (lower than v28 0.1029), effective rank 17.94.

## Verification
- Tests: `test_v3_faithful_euclidean_logits_and_dual_loss_terms` (exact unmasked dot product; summed CE backward gives anchor-only fused grads and candidate grads) and `test_v3_faithful_dual_geometry_training_reduces_loss` (loss decreases; two-catalog stats contract; unit norm). Full v29 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
