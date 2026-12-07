# Issue #794 contract — curvature-adaptive K_geo v12 on graphm3 (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue794/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` (file-by-file; not `_archive/`, not `graphcoord_curvature/`) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq` |
| calibration | `results/research/issue572/motif_tri_curvdiff2_coords.npz` + `curvdiff_m3_stats.json` |
| motif | `GM3.triangle_adjacency(graph)` |
| references | v7 m3 target `results/research/issue761/graphm3_geokernel_v7_coords.npz`; v11 wedge target `results/research/issue785/graphwedge_geokernel_v11_coords.npz`; v11 m4 target (diagnostic) |

## v12 mechanism (one continuous analytic formula, no branch)

```
A       = Σ relu(-c_k) / Σ |c_k|              negative-curvature mass fraction
alpha   = clip(A / A_ref, 0, 1)               A_ref = 0.1418421284 (frozen wedge calibration)
scale   = (1-alpha) q50(D_full) + alpha q25(D_full)
z       = 2.0 (1-(D/scale)^2) + 0.5 (1-mean r) + 0.2 Σ (|c|/Σ|c|)(1-r)
f_bal   = DECAY_CAP z / (DECAY_CAP + |z|)     DECAY_CAP = 1.0
m_asym  = clip(a + b z, L, H)                 v11 affine transfer constants
m       = (1-alpha) f_bal + alpha m_asym
g_eff   = g clip(‖c‖/‖c_ref‖, 0, 1)           c_ref = #572 m3 curvatures
K       = exp(g_eff m)
```

- All-positive curvature ⇒ `alpha = 0` ⇒ the v7 balanced median-centred kernel, bit-for-bit on
  the graphm3 calibration.
- Negative-curvature mass at the wedge calibration ⇒ `alpha = 1` ⇒ the v11 asymmetric kernel
  (up to the `1e-12` placement in the scale division; measured max field difference `2.2e-13`).
- The regime weight is a continuous function of `c` (monotone over the m3→wedge interpolation,
  max step `< 0.01`), and `‖c‖ → 0` drives `g_eff → 0` so `K → 1` continuously from any direction.
- `‖c‖ = 0` or `g = 0` returns exact ones and the target build takes `GM3.build_arrays`
  bit-identically. No motif branch, no lookup, no double-kernel product, no `+1` head.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis: v12 vs v7 (m3) and v11 (wedge, m4) kernel distributions, >10% divergence, sign agreement, Procrustes; m3-v7 and wedge-v11 `< 0.05` | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `diagnose.py` |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff | `PROVENANCE.json` |
| C3 | target + identity + sidecar; full pytest (zero-curvature bit equality, `c→0` continuity, positive/mixed compatibility, self-loop removal, same-degree control, gradcheck, zero weight, cross-motif no-branch consistency); 4-rank DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `DDP_SMOKE.log` |
| C4 | evidence under `results/research/issue794/`, issue closed, no training | filesystem check |

## Failure semantics

Numeric defect → repair in the tree and rerun only affected tests. Constants are the documented
v7/v11 values plus the calibration-derived asymmetry reference; no refit, no tuning.
