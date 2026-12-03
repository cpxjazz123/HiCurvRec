# Issue #553 contract — CurvDiffM4RQ (phase-two migration 2/3)

## Mechanism and frozen constants
Exactly #550's `curvdiff.py` geometry, with only the motif source (`graphm4.motif_matrix`)
and target identity changed. Constants are frozen verbatim:
`RANK=32, BLOCKS=4, BLOCK_DIM=8, SECOND_ORDER=0.5, CMAX=1.0, BETA=0.70, EPS=1e-5,
HUBER_DELTA=0.2, ANCHOR=1e-2, SEED=42, PAIRS=131072, HOLDOUT=0.2, STEPS=3000, LR=1e-2,
ALPHA_LR=1e-2, ATANH_MAX=1-1e-5`.
`_abs_curvature(c)=sqrt(|c|.clamp_min(1e-24))` stays fully autograd; all three branches use
`exp_map -> Möbius add -> log_norm`; dynamic 4-block RMS scales and one global isotropic
endpoint sd; pure `G=S+0.5S^2` graphm4 diffusion, no `beh` signal.

## Targeted root cause / causal path
Targets H13: graphm3's low Euclidean distortion left no room for the isotropic endpoint to
benefit from adaptive curvature. Graphm4 has a denser, 4-ring-driven target (coverage
`0.983169`, Euclidean `audit_loss` ~0.0816); the same curvature fit can alter the quantized
code geometry more strongly.

## Falsifiable prediction
Stage3 `test_R@10` on the same 24,772 test rows exceeds graphm4 `2,306` hits if H13 holds;
if it is `<= 2,306`, the zero-hand-change mechanism does not transfer to graphm4 (H14), and
the result is a negative but valid cross-motif boundary. No multi-seed, no tuning, no
re-training of the Euclidean baseline.

## Decision metrics
- Primary: Stage3 hits / R@10 vs graphm4 `0.09308897` (`2,306`).
- Target: graphm4 `c*` (4×8), coverage exactly `0.983169`, three-way raw and isotropic
  held-out distortion (SVD_32 vs c=0 vs adaptive).
- Stage2: SID SHA, `export_check differing_items == 0`, collision/occupancy, `quant_error`,
  `l1_hard_er`, `audit_loss`, `audit_swap_delta`, `head_max_rank_diff == 0`.
- Stage3: L1/L2/L3/4th first failures, conditional survival, zero-hit shares, `er`, paired
  row swaps vs graphm4 / graphm3 / graphwedge / #550 / #551 / base_rq / R2 163 / R2 123.

## Inputs and output
Baseline copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` (read-only).
Candidate: `stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq` (not under `graphcoord/`).
Inputs: `assets/behavior_graph_2018/undirected.npz`, `item_ids.npy`, `metadata.json`,
`results/stage0_build_parquet_2018/train.parquet`, graphm4 init
`results/research/issue495/motif_sq_coords.npz`.
Output target: `results/research/issue553/motif_m4_curvdiff_coords.npz` with
`target_identity.json` sidecar; Stage2/3/4 artifacts under the usual roots; R2 archive
after a complete six-piece Stage3 run.
