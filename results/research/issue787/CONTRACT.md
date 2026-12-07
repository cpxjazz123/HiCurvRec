# Issue #787 contract — K_geo v11 migration to graphm4 (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue787/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` (file-by-file; not `_archive/`, not `graphcoord_curvature/`) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq` |
| calibration | `results/research/issue553/motif_m4_curvdiff_coords.npz` + `curvdiff_stats.json` |
| mechanism | identical to graphwedge v11: `z = 2.0 s_abs + 0.5 s_global + 0.2 Σ(|c|/Σ|c|)(1−r)`, `m(z) = clip(−0.2781295757 + 0.2699537999 z, −4.5139379954, 0.5050986914)`, `g_eff = g·clip(‖c‖/‖c_ref‖, 0, 1)`, `K = exp(g_eff·m)`; no refit, no lookup, no motif branch, no double kernel, no `+1` head |

`c_ref` is the graphm4 calibration curvature vector `[0.06044503, 0.30880156, 0.06943120,
0.51510966]`, so `g_eff = g` exactly at the calibration, and `‖c‖ → 0` gives `K → 1`
continuously. The gain `g` is read from `issue553/curvdiff_stats.json`
(`audit.audits.{zero_curvature,adaptive}.raw.log_distortion`), not hardcoded.

## Structural choices

- `curvdiff_m4.py` and `zero_diag.py` are added from the m4 kernel lineage (`graphm4_geokernel_v5_rq`)
  — the same block manifold distances the #553 calibration was fitted with, and the explicit
  zero-diagonal diffusion that SciPy 1.13.1 needs.
- `graphcoord.py` keeps the m4 source's frozen `TARGET_*` constants and gains the stable
  canonicalising `truncated_svd` from #751/#777 (only `truncated_svd` + `DEGENERATE_RTOL`
  changed vs the copy source). This is the same stable-SVD surface every K_geo arm since #777
  uses.
- Non-zero branch: motif → weighted motif adjacency (`GM4.square_motif_adjacency` ⊙ K) →
  `ZD.build_arrays` (normalisation `S + 0.5 S²`, rank-32 SVD, standardisation). Zero branch:
  `GM4.build_arrays(graph, ids)` bit-identically.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen graph/item/train metadata SHA, `model/*.py` zero diff | `PROVENANCE.json` |
| C2 | zero-curvature `K≡1` and bit-identical `GM4.build_arrays`; `c→0` continuity both signs; all-positive and mixed curvature; no lookup/motif branch/double kernel; `K>0` bounded, zero-diagonal symmetric | `tests/test_geokernel_v11_m4.py`, `PYTEST.log` |
| C3 | target `.npz` + `identity.json` + `target_identity.json`; K distribution; zero drift; full pytest; 4-rank DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `DDP_SMOKE.log` |
| C4 | evidence under `results/research/issue787/`, issue closed, no training | filesystem check |

## Failure semantics

Numeric defect → repair in the tree and rerun only affected tests. Any constant change would
contradict "严禁重拟合参数"; the affine constants are pinned to the issue text by a test.
