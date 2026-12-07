# Issue #791 verdict — K_geo v11 migration to graphm3 (no training)

**INFRA_MODE = FROZEN.** Implementation-only; no Stage2/SID/Stage3/Stage4/R2. No parameter was
refit: the affine constants are the graphwedge v11 values, pinned by a test.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen graph/item/train SHA, `model/*.py` zero diff | copied from `graphcoord/TIGER_2018_graphm3_rq`; `model_diff_vs_copy_source: []`; added `curvdiff_m3.py`, `zero_diag.py`, `geokernel_v11_m3.py`, its test, sidecar; changed `graphcoord.py` (stable SVD + `DEGENERATE_RTOL` only) and `train_rqvae.py` (arm/kernel wiring); calibration coords `e8d152d8…`, stats `2b61a6ec…` | `PROVENANCE.json` sha256 `aa7ccb00…` | PASS |
| C2 | zero-curvature `K≡1` and bit-identical `GM3.build_arrays`; `c→0` continuity both signs; all-positive and mixed curvature; no lookup/motif branch/double kernel; `K>0` bounded, zero-diagonal symmetric | exact ones; end-to-end zero branch equals `GM3.build_arrays` on all six array keys; `K(+c)=K(-c)` exactly and `|K(±1e-6·c)−1|<1e-5`; bounded by `exp(g_eff·[LO,HI])`; source free of `.npz`/`np.interp`/spline; `(out−out.T).nnz == 0`, self-loops dropped | `tests/test_geokernel_v11_m3.py`, `PYTEST.log` sha256 `a5e58801…` | PASS |
| C3 | target `.npz` + identity + sidecar; K distribution; zero drift; full pytest; 4-rank DDP smoke | target `dbb89d94…` (digest `56e9af76…`, 7,852 valid — exactly the #572 m3 calibration mask, 146,894 directed motif entries); kernel `[0.483652, 1.071741]`, q25/q50/q75 `0.83946/0.91173/0.96319`, mean `0.891380`, enhanced `8.10%` / damped `91.90%`; recompute-vs-identity drift `0.0` (1e-12); **56 passed**; `DDP_OK world=4` | `BUILD_TARGET.log` sha256 `8e3d4fa3…`, `TARGET_COMPARE.json` sha256 `97f849c5…`, identity `44a83651…`, sidecar `e9385d82…`, `DDP_SMOKE.log` sha256 `bc6b3b16…` | PASS |
| C4 | evidence under `results/research/issue791/`, close, no training | all evidence present; no `_runs/*graphm3_geokernel_v11*`, no run directory in the tree, no `results/stage3_T5Train/*graphm3_geokernel_v11*` | filesystem check | PASS |

## Calibration binding

- `issue572/motif_tri_curvdiff2_coords.npz` sha256 `e8d152d8…`, `curvdiff_m3_stats.json`
  sha256 `2b61a6ec…`.
- Curvatures `[0.59174591, 0.54325897, 0.51090944, 0.38133621]` (all positive), block scales
  `[0.97127545, 0.98221207, 0.98285216, 0.97901696]`, gain `0.16092168717454267`.
- `‖c_ref‖ = 1.0255434117`, so `g_eff = g` at the calibration and `K → 1` continuously as
  `‖c‖ → 0`. The field is milder than the wedge one (`mean 0.891`) because the m3 gain is
  smaller; no constant was changed.

## Target comparison (diagnostic, not a gate)

Procrustes of the kernel target onto the frozen #572 m3 calibration coordinates: scale `0.91851`,
residual `0.39539` over the 7,852 shared valid nodes (`TARGET_COMPARE.json`). Recorded for the next
audit; not an acceptance threshold.

## Knowledge increment

- The v11 mechanism ports to the triangle motif with the same invariants; the ternary
  (`(A²)·A`) weights mean the kernel field is computed on 146,894 directed entries and the mask
  shrinks to 7,852 nodes — the migration changes the geometry, not the kernel.
- `block_distance`/`exp_map`/`mobius_add`/`log_norm` hash identically between the m3 and m4
  modules, so the #572 calibration distances are consumed with the same manifold code.
- Whether the m3 field improves recall is untestable here; it belongs to the second-segment run
  issue.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, gain continuity, identity-bound trainer; no stub).
2. Necessary tests executed — **yes**, 56 passed with logs; 4-rank smoke exit 0.
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; only the candidate tree and issue evidence written).
5. Remaining executable task in this issue — **none**.

Result: **COMPLETED**.
