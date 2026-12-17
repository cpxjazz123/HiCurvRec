# MotifGraphSID v33 Normalized Candidate-Table Prototype Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,772 events (0 dropped), unnormalized Xavier candidate table with separate weight decay 0.1.

## Objective
Sum at unit temperature of two full-catalog cross-entropies:
- `CE(query @ candidate_table.T, target)` — v3-exact Euclidean ranking, no self mask; trains candidate table and fused anchors.
- `CE(Lorentz(query, normalize(candidate_table.detach())), target)` — full-catalog self-excluded Lorentz ranking against normalized detached candidate-table rows (angle-only learned table prototypes covering all 9913 items including invalid fused items); gradients flow only into fused anchors; candidate table stop-gradient.

v30 radial candidate-table prototypes (un-normalized learned norms) achieved second-best hyperbolic Stage3 0.103020 and best Stage2 collision 0.035; v29 fused-unit prototypes remain best hyperbolic 0.103544. v33 removes radial norm variation from learned table prototypes and keeps full 9913 catalog with all 24772 events. Target sha256 `cfaf3aa3...`, digest `58cea50f...`; training top10 0.2093, outer val top10 0.09912, effective rank 21.58, mean pairwise cos 0.1290.

## Verification
- Tests: `test_normalized_candidate_prototype_logits_uses_unit_table_directions` (exact unit-normalized detached table prototypes; anchor-only fused gradients; candidates grad None) and `test_normalized_table_prototype_dual_geometry_training_reduces_loss` (loss decreases; normalized-table stats contract; unit norm). Full v33 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
