# Issue #787 verdict — K_geo v11 migration to graphm4 (no training)

**INFRA_MODE = FROZEN.** Implementation-only; no Stage2/SID/Stage3/Stage4/R2. No parameter was
refit: the affine constants are the graphwedge v11 values, pinned by a test.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen graph/item/train SHA, `model/*.py` zero diff | copied from `graphcoord/TIGER_2018_graphm4_rq`; `model_diff_vs_copy_source: []`; added `curvdiff_m4.py`, `zero_diag.py`, `geokernel_v11_m4.py`, its test, sidecar; changed `graphcoord.py` (stable SVD + `DEGENERATE_RTOL` only) and `train_rqvae.py` (arm/kernel wiring); frozen graph `21307d05…`, items `bec0dd07…`, train `813b24be…`, metadata `7b6ccc7f…` | `PROVENANCE.json` sha256 `346064ac…` | PASS |
| C2 | zero-curvature `K≡1` and bit-identical `GM4.build_arrays`; `c→0` continuity both signs; all-positive and mixed curvature; no lookup/motif branch/double kernel; `K>0` bounded, zero-diagonal symmetric | kernel returns exact ones; end-to-end `build_target` zero branch equals `GM4.build_arrays` on `raw/coords/mu/sd/valid/item_ids`; `K(+c)=K(-c)` exactly and `|K(±1e-6·c)−1|<1e-5`; bounded by `exp(g_eff·[LO,HI])`; source has no `.npz`/`np.interp`/spline; `(out−out.T).nnz == 0`, self-loops dropped | `tests/test_geokernel_v11_m4.py`, `PYTEST.log` sha256 `1b48a332…` | PASS |
| C3 | target `.npz` + identity + sidecar; K distribution; zero drift; full pytest; 4-rank DDP smoke | target `c56094b4…` (digest `fceb7296…`, 9,754 valid, 786,506 motif entries); kernel `[0.768711, 1.052848]`, q25/q50/q75 `0.91636/0.93800/0.97229`, mean `0.946326`, enhanced `13.16%` / damped `86.84%`; recompute-vs-identity drift `0.0` (unit test, 1e-12); **53 passed**; `DDP_OK world=4 loss=1.63077152 coord=0.00829349` | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `graphm4_geokernel_v11_identity.json` sha256 `bbc5284d…`, sidecar `1432006c…`, `DDP_SMOKE.log` sha256 `9612c0ae…` | PASS |
| C4 | evidence under `results/research/issue787/`, close, no training | all evidence present; no `_runs/*graphm4_geokernel_v11*`, no run directory in the tree, no `results/stage3_T5Train/*graphm4_geokernel_v11*` | filesystem check | PASS |

## Calibration binding

- `issue553/motif_m4_curvdiff_coords.npz` sha256 `b04467a7…`, stats sha256 `9dff8c04…`.
- Curvatures `[0.06044503, 0.30880156, 0.06943120, 0.51510966]` (all positive), block scales
  `[0.94642073, 0.98202902, 0.97300678, 0.98905528]`, gain `0.11637523745540235` derived from
  `audit.audits.{zero_curvature,adaptive}.raw.log_distortion` exactly as in the wedge arm.
- `‖c_ref‖ = 0.6075941550`, so `g_eff = g` at the calibration and `K → 1` continuously as
  `‖c‖ → 0`. The milder field (`mean 0.946` vs the wedge `0.671`) follows the m4 calibration's
  four-times smaller gain; no constant was changed.

## Target comparison (diagnostic, not a gate)

Procrustes of the kernel target onto the frozen #553 m4 calibration coordinates: scale `0.94122`,
residual `0.33793` over the 9,754 shared valid nodes (`TARGET_COMPARE.json`). This is the
distortion expected from re-weighting the motif spectrum with the v11 field; it is recorded for
the next audit, not used as an acceptance threshold.

## Knowledge increment

- The v11 mechanism ports cleanly to a different motif: zero-curvature equivalence, sign symmetry,
  boundedness and the stable SVD all hold with m4's own calibration; the only numeric changes come
  from the m4 gain and block scales.
- The 4-ring motif has 786,506 directed entries (vs 230,728 wedge entries) and 9,754 motif-valid
  nodes (168 masked, one more than the calibration's 167), so the migration changes the graph
  geometry, not the kernel.
- Whether the m4 field improves recall is untestable here and belongs to the second-segment run
  issue.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, gain continuity, identity-bound trainer; no stub).
2. Necessary tests executed — **yes**, 53 passed with logs; 4-rank smoke exit 0.
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; only the candidate tree and issue evidence written).
5. Remaining executable task in this issue — **none**.

Result: **COMPLETED**.
