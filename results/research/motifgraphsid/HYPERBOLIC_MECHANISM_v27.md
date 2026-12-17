# MotifGraphSID v27 Dual-Geometry Hyperbolic View Fusion Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Valid-only catalog 9885, 24,734 events after dropping 38 anchors whose target is outside the valid catalog.
- Candidate table restored to v3 unnormalized Xavier normal initialization (no row normalization) with separate weight decay 0.1; stop-gradient fused prototypes from v25.

## Objective
Equal-weight average of two self-excluded ranking cross-entropies:
- `L_euclid`: Euclidean dot product `fused[anchor] @ candidate_table.T` (masked self logit), supplying the strong discriminative gradient of the v3 target (teacher top10 0.2269).
- `L_lorentz`: Lorentz negative-distance logits between fused anchor tangents and detached fused catalog prototypes, supplying hyperbolic prototype alignment without per-item overfit.

Loss = `0.5 * (CE(L_euclid, t) + CE(L_lorentz, t))`, no new tunable hyperparameter. Validation scoring uses the same average `dual_geometry_hyperbolic_logits`.

## Expected Role
v26 showed hyperbolic-only distances on the unit tangent sphere are bounded (CE near log catalogue 9.2, teacher val top10 0.0937); v3 Euclidean dot-product CE reached teacher 0.2269 and best Stage3 0.1041. Dual geometry combines both signals while keeping the exported target on the unit Lorentz tangent sphere. Target values: sha256 `2a141a4e...`, digest `29be81c8...`; teacher outer val top10 0.10282 (best v21+), target effective rank 17.91, mean pairwise cos 0.1297.

## Verification
- Tests: `test_dual_geometry_hyperbolic_logits_combines_euclidean_table_and_lorentz_prototype` (exact 0.5 average; candidate grad nonzero; fused gradient only on anchor rows) and `test_dual_geometry_hyperbolic_view_fusion_training_reduces_loss` (loss decreases; stats dual-geometry contract; unit norm). Full v27 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
