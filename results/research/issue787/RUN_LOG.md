# Issue #787 run log — K_geo v11 migration to graphm4 (no training)

**INFRA_MODE = FROZEN.** Implementation-only: no Stage2/SID/Stage3/Stage4/R2 was run.

## Timeline (2026-12-07, +11:00)

| time | step | artifact |
|---|---|---|
| 11:40 | tree copied file-by-file from `graphcoord/TIGER_2018_graphm4_rq` | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq/` |
| 11:41 | `curvdiff_m4.py` + `zero_diag.py` added; stable `truncated_svd` ported into `graphcoord.py`; kernel + tests + trainer wiring written | tree |
| 11:43 | red state before the target exists | `PYTEST_RED.log` (4 failed, 49 passed) |
| 11:47 | target, identity, sidecar and drift report built | `build_target.py`, `BUILD_TARGET.log`, `TARGET_COMPARE.json` |
| 11:49 | full suite green | `PYTEST.log` (53 passed) |
| 11:50 | provenance manifest | `provenance.py`, `PROVENANCE.log`, `PROVENANCE.json` |
| 11:51 | 4-rank gloo smoke | `DDP_SMOKE.log` |

## Copy and modules

- Copy source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` only (not `_archive/`, not
  `graphcoord_curvature/`); `model/*.py` byte-identical (`PROVENANCE.json`: `model_diff: []`).
- Added `curvdiff_m4.py` (the #550/#553 block manifold distances) and `zero_diag.py` (explicit
  diagonal zeroing for SciPy 1.13.1), both from the m4 kernel lineage.
- `graphcoord.py` keeps every m4 frozen constant and hash; only `truncated_svd` (stable
  canonicalising version, margin `max(rank+8, 2·rank)`) and `DEGENERATE_RTOL` differ from the
  copy source.
- `geokernel_v11_m4.py`: graphwedge v11 formula verbatim, bound to the #553 calibration
  (`curvatures`, `block_scales`, gain via `audit.audits.{zero_curvature,adaptive}`).
- `train_rqvae.py`: `ARM_NAME = TIGER_2018_graphm4_geokernel_v11_rq`, kernel import, identity
  binding (`MOTIF_IDENTITY`), mechanism/schema/issue labels.

## Mechanism

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295756934051 + 0.26995379986688933 z,
             -4.513937995365573, 0.505098691380538)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1)          ‖c_ref‖ = ‖#553 curvatures‖ = 0.6075941550
K     = exp(g_eff · m(z))
```

No lookup table, no motif branch, no double-kernel product, no `+1` head; no refit (constants
pinned by a unit test). `g = 0.11637523745540235` from the #553 stats; `g_eff = g` exactly at the
calibration and `K → 1` continuously as `‖c‖ → 0`.

## Target and verification

- Target `results/research/issue787/graphm4_geokernel_v11_coords.npz` sha256 `c56094b4…`,
  digest `fceb7296…`, 9,754 valid nodes, 786,506 directed motif entries; kernel
  `[0.768711, 1.052848]`, q25/q50/q75 `0.91636/0.93800/0.97229`, mean `0.946326`,
  enhanced `13.16%` / damped `86.84%`; identity sha256 `bbc5284d…`, sidecar `1432006c…`.
- Rebuilding the target reproduces the same sha256 (deterministic build).
- Red-before-green: `4 failed / 49 passed` before the target existed (`PYTEST_RED.log`); after the
  build **`53 passed`** (`PYTEST.log`).
- 4-rank gloo smoke **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (`DDP_SMOKE.log`).
- Procrustes of the kernel target onto the frozen #553 coordinates: scale `0.94122`, residual
  `0.33793` (diagnostic only, `TARGET_COMPARE.json`).

## Forbidden operations

Stage2, SID export/admission, Stage3, Stage4, R2: **not run**. No parameter refit.
