# Issue #827 — `K_geo v20` on `graphm4` (2/5): implementation and diagnosis

Arm: `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq` (Part 1 only; no training).
Kernel: `geokernel_v20_m4.py` — the #826 v20 formula unchanged
(`TRANSITION_LOW=0.265`, `TRANSITION_WIDTH=0.02`), bound to the frozen #553 graphm4
calibration and the `GM4` square-motif adjacency. Calibration curvatures
`[0.06045, 0.30880, 0.06943, 0.51511]`, gain `0.116375`, anisotropy `0.789458` → `w = 1`
(the v9 score composition + `tanh`).

Target: `results/research/issue827/graphm4_geokernel_v20_coords.npz`
sha256 `7fbf2a332130d6e71c91970933e5879c8a66426acf3ba9eb2d296fb55d638537`,
digest (identity), valid 9,754, motif edges 786,506.

## Kernel distributions

| quantity | v20 | v11 #788 | v5 #753 |
|---|---:|---:|---:|
| min | **0.890155** | 0.768711 | 0.765273 |
| q25 | 0.953715 | 0.916362 | 0.914841 |
| q50 | 0.993614 | 0.938003 | 0.937476 |
| q75 | 1.040748 | 0.972294 | 0.973794 |
| max | **1.110925** | 1.052848 | 1.060543 |
| mean | **0.997690** | 0.946326 | 0.946915 |
| enhanced share | **0.460220** | 0.131557 | 0.144497 |
| damped share | **0.539780** | 0.868443 | 0.855503 |

v20 is symmetric-like around 1 (the v9 `tanh` amplitude centred by the v9 score), much
narrower and less damped than the v11/v5 affine-envelope kernels. Its field correlates
with v11 at Pearson `0.8169` / Spearman `0.8009` (max abs difference `0.1678`).

## RANK=32 target comparison

| reference | hits (# Stage3) | Procrustes vs v20 | scale |
|---|---:|---:|---:|
| v11 #787 | 2,340 | **0.183102** | 0.98309 |
| v5 #753 | 2,368 | **0.181329** | 0.98342 |
| #553 curvdiff | 2,313 | **0.341234** | 0.94002 |

Shared valid: 9,754 (all three references).

## Spectrum (diffusion matrix, top-32 SVD)

| quantity | v20 | v11 |
|---|---:|---:|
| top-5 singular values | 1.49400, 0.92370, 0.73358, 0.64359, 0.47166 | 1.49403, 0.92917, 0.74074, 0.64654, 0.46919 |
| effective rank | **24.389** | 24.091 |

The singular spectrum is essentially preserved (identical leading value; effective rank
slightly higher). The 0.183 Procrustes is therefore a kernel-reweighting effect, not a
spectral collapse.

## Health assessment (the #827 question)

**v20 on graphm4 is numerically healthy but materially different from v11; it is a
legitimate new target, not a v11 reproduction.**

- valid, non-collapsed target: 9,754 nodes, full-rank-32 spectrum (effective rank 24.39),
  no NaN/inf, kernel in `[0.890, 1.111]` positive and bounded;
- structure: zero-diagonal symmetric weighted adjacency (`(out-out.T).nnz = 0`), stored
  CSR order, `GM4.build_arrays` bitwise at zero curvature;
- geometry: the v9 score + `tanh` branch re-centres the kernel at 1 and narrows the damping
  (`enhanced 46.0%` vs v11 `13.2%`); field Pearson vs v11 is `0.817`, so it encodes a
  different edge geometry (expected — it is the v9 branch on the m4 calibration);
- because v20 is not a v11 drop-in (`Procrustes 0.183`), a future Stage3 must be treated as
  a fresh mechanism run compared against v5 `2,368`, v11 `2,340`, #553 `2,313`; whether the
  new geometry improves recall is not decidable without that authorized run.

There is no fidelity threshold to declare FAIL here: the issue asks for a health verdict,
and the target meets every structural/numerical invariant while being explicitly distinct
from v11.

## Hard constraints

- zero curvature / zero gain: `K ≡ 1` exact and `build_target` bitwise `GM4.build_arrays`
  (`test_zero_curvature_end_to_end_matches_graphm4_bitwise`);
- `c → 0`, `g → 0+` continuous (`test_kernel_is_continuous_*`);
- weighted adjacency `K>0`, `diag=0`, `(out-out.T).nnz == 0`, stored CSR order
  (`test_weighted_adjacency_is_zero_diagonal_and_symmetric`);
- same-degree topology control (`test_same_degree_topologies_produce_different_m4_motifs`);
- one formula, `w` from the curvature anisotropy only; no motif branch, no `.npz` lookup
  (`test_no_motif_branch_and_no_lookup`, `test_five_motif_unified_regimes`).

## Test evidence

`PYTEST.log`: **57 passed** (exit 0). `DDP_SMOKE.log`: real `world_size=4` gloo run,
loss `34.11130952963604`, gradient finite and nonzero. `RED_PROOF.log`: the #787 v11 kernel
has no `score_transition`/`TRANSITION_*` (red). `PROVENANCE.json`: 14 sourced files
identical, `graphcoord.py` + `train_rqvae.py` modified, 6 added, `model/*.py` 4/4
byte-identical.
