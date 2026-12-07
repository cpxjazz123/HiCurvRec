# Issue #791 run log — K_geo v11 migration to graphm3 (no training)

**INFRA_MODE = FROZEN.** Implementation-only: no Stage2/SID/Stage3/Stage4/R2 was run.

## Copy and modules

- Tree copied file-by-file from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` (no `_archive/`,
  no `graphcoord_curvature/`); `model/*.py` byte-identical (`PROVENANCE.json`: `model_diff: []`).
- Added `curvdiff_m3.py` and `zero_diag.py` from the m3 kernel lineage (`graphm3_geokernel_v5_rq`).
  The distance primitives (`block_distance`, `exp_map`, `mobius_add`, `log_norm`) hash identically
  to the m4 module; only `manifold_distance`'s surrounding file content differs (an extra
  `GeoTarget` class, dead for this tree).
- `graphcoord.py` keeps every m3 frozen constant (including the #488 target hashes) and replaces
  only `truncated_svd` with the stable canonicalising version plus `DEGENERATE_RTOL`.
- Added `geokernel_v11_m3.py` (graphwedge v11 formula verbatim, bound to #572 m3 calibration and
  `GM3.triangle_adjacency`) and `tests/test_geokernel_v11_m3.py`; rewired `train_rqvae.py`
  (`ARM_NAME`, kernel import, identity binding, mechanism/schema/issue labels).

## Mechanism

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295756934051 + 0.26995379986688933 z,
             -4.513937995365573, 0.505098691380538)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1)          ‖c_ref‖ = ‖#572 m3 curvatures‖
K     = exp(g_eff · m(z))
```

`g` is read from `issue572/curvdiff_m3_stats.json` (`zero_curvature` vs `adaptive`
`log_distortion`); `g_eff = g` exactly on the calibration and `K → 1` continuously as
`‖c‖ → 0`. No lookup, no motif branch, no double-kernel product, no `+1` head.

## Verification

- Red-before-green: first suite run before the target exists (`PYTEST_RED.log`).
- Target `results/research/issue791/graphm3_geokernel_v11_coords.npz` + identity + sidecar; K
  distribution and drift report in `BUILD_TARGET.log` / `TARGET_COMPARE.json`.
- Full suite: `PYTEST.log`.
- 4-rank gloo smoke: `DDP_SMOKE.log`.

## Forbidden operations

Stage2, SID export/admission, Stage3, Stage4, R2: **not run**. No parameter refit.
