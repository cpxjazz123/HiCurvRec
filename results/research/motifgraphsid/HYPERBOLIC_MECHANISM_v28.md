# MotifGraphSID v28 Product-of-Experts Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Valid-only catalog 9885, 24,734 events after dropping 38 anchors whose target is outside the valid catalog.
- Unnormalized Xavier normal candidate table with separate weight decay 0.1; stop-gradient fused prototypes; self-excluded logits.

## Objective
Product-of-experts combination (sum of logits, no 0.5 averaging):
- `L_euclid`: Euclidean dot product `fused[anchor] @ candidate_table.T` with self logit masked.
- `L_lorentz`: Lorentz negative-distance logits between fused anchor tangents and detached fused catalog prototypes.
- Total logits `L = L_euclid + L_lorentz`; single cross-entropy `CE(L, t)`.

v27 averaged the two logits (temperature 2) and reached new best hyperbolic R@10 0.101889. v28 keeps native logit scale and requires the two experts to agree multiplicatively; validation scoring uses the same summed logits `poe_dual_geometry_hyperbolic_logits`. Expected: target rank 22.56 (near v3 25.31), train top10 0.2047, validation top10 0.10290. Target sha256 `cec0e209...`, digest `74d39f1f...`.

## Verification
- Tests: `test_poe_dual_geometry_hyperbolic_logits_sums_euclidean_table_and_lorentz_prototype` (exact sum; candidate grad nonzero; fused gradient only on anchor rows) and `test_poe_dual_geometry_hyperbolic_view_fusion_training_reduces_loss` (loss decreases; stats PoE contract; unit norm). Full v28 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
