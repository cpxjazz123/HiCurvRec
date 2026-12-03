# Issue #551 contract — CurvDiffM3v2RQ (zero-hand-change migration)

## Mechanism
Exactly #550's `curvdiff.py`: full-autograd `sqrt(|c|.clamp_min(1e-24))`, complete
`exp→Möbius→log` for every branch, dynamic 4-block RMS scales, global isotropic endpoint sd;
constants `RANK=32, BLOCKS=4, BLOCK_DIM=8, SECOND_ORDER=0.5, CMAX=1.0, BETA=0.70, EPS=1e-5,
HUBER_DELTA=0.2, ANCHOR=1e-2, SEED=42, PAIRS=131072, HOLDOUT=0.2, STEPS=3000, LR=1e-2,
ALPHA_LR=1e-2, ATANH_MAX=1-1e-5`. The only changes are the motif source (`GM3.motif_matrix`)
and the target identity; no tuning or curvature prior.

## Inputs / output
Triangle motif `A_tri=(A²)∘A`, `G=S+0.5S²`; `Y⁰` = #488 `motif_tri_coords.npz` coords; valid
7,852 / 9,922 (coverage `0.7913727071155009`). Output target
`results/research/issue551/motif_tri_curvdiff2_coords.npz` (schema compatible with `GraphTarget`),
`target_identity.json` sidecar; Stage2/3/4 and R2 as usual.

## Decision
Gradcheck <1e-5, continuity, isotropic equality; three-way held-out audit raw and isotropic;
Stage3 hits `> 2,468` (graphm3) is the mechanism verdict. Report the cross-motif curvature
difference vs #550 `[-0.3187,+0.6222,+0.6609,+0.6451]`.
