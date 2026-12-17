# MotifGraphSID v34 Fused-Aligned Candidate-Table Initialization Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), 24,734 events (38 dropped), candidate table weight decay 0.1.
- Objective identical to v29: sum at unit temperature of v3-exact full-catalog 9913 Euclidean CE (no self mask) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE.

## Mechanism Change
- Candidate-table rows are initialized from the initial `ViewFusion` unit directions for catalog items with valid views (rows normalized to unit norm), while invalid/missing items keep normalized Xavier random rows. This aligns the Euclidean candidate table and hyperbolic fused prototypes at initialization instead of starting from independent Xavier rows.
- No hyperparameter changes: `lr=0.001`, `weight_decay=0.0001`, candidate weight decay `0.1`, 500 epochs, batch 2048, seed 42.
- Target sha256 `f7a75f98...`, digest `c1c84d02...`; teacher train top10 0.1889, outer val top10 0.10078; target effective rank 18.89, mean pairwise cos 0.1278, norms in `[1-1.2e-7, 1+1.2e-7]`.

## Verification
- Test `test_fused_aligned_candidate_table_initialization_matches_initial_fused_directions`: with `lr=0`, verifies all candidate-table rows have unit norm and rows for valid catalog items exactly match normalized initial fused directions. Full v34 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
