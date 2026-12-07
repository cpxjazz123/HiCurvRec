# Issue #799 contract — K_geo v13 on graphrecip (implementation only, no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue799/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (file-by-file; not `_archive/`, not `graphcoord_curvature/`) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq` |
| graph | `assets/behavior_graph_2018/forward.npz` (sha256 `775f99b7…`), motif `GR.reciprocal_adjacency` |
| calibration | `results/research/issue729/motif_recip_mixed_coords.npz` (sha256 `901f4a83…`, digest `5e4c4541…`) + `mixed_curvdiff_stats.json` |
| calibration values | `c = [-0.9943333268, -0.9941499233, 0.4974428117, 0.1854707003]`, `g = 0.4682784543`, `alpha = 1` |
| model | `model/*.py` byte-identical to the copy source (verified in `PROVENANCE.json`) |
| references | v9 recip kernel (`TIGER_2018_graphrecip_geokernel_v9_rq`), v9 target (`issue770`) |

## Mechanism (the #796/#797 formula, re-bound)

```
r_k      = (d_k / sigma_k)^2
D_full   = sqrt(sum_k d_k^2)
alpha    = clip(sum(relu(-c))/sum|c| / A_ref, 0, 1)        A_ref = 0.1418421284
scale    = (1-alpha) q50(D_full) + alpha q25(D_full)
z        = 2.0 (1-(D_full/scale)^2) + 0.5 (1-mean r) + 0.2 sum_k (|c_k|/sum|c|)(1-r_k)
s_z      = (q75(z) - q25(z)) / 1.349
cap      = WEDGE_GAIN_REF / g                              WEDGE_GAIN_REF = 0.4050936609
f_bal    = cap (z/s_z) / (cap + |z/s_z|)
m_asym   = clip(-0.2781295756934051 + 0.26995379986688933 z, -4.513937995365573, 0.505098691380538)
m        = (1-alpha) f_bal + alpha m_asym
g_eff    = g clip(‖c‖/‖c_ref‖, 0, 1)                       c_ref = issue729 curvatures
K        = exp(g_eff m)
```

No refit, no motif branch, no lookup, no `K_-·K_+`, no `+1` head. Weights follow the stored CSR
order of `GR.reciprocal_adjacency` (no `sort_indices()` after the block distances).

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | baseline git SHA, copy manifest, per-file SHA-256, mechanism diff, frozen inputs, `model/*.py` zero diff, sidecar keys `path`/`sha256`/`content_digest` | `PROVENANCE.json`, `PROVENANCE.log`, `target_identity.json` |
| C2 | zero-curvature `K≡1` + bit-identical `GR.build_arrays`; `c→0` both signs; `g→0+`; positive/mixed compatibility; no branch/lookup/`K_-·K_+`/`+1`; `K>0` bounded, `setdiag(0)`, symmetric, order-preserving CSR | `PYTEST.log` (56 passed) |
| C3 | target + identity + sidecar with K distribution, `alpha` value, zero drift; full pytest; real `world_size=4` DDP smoke; evidence under `results/research/issue799/` | `BUILD_TARGET.log`, `DIAGNOSIS.json/.md`, `TARGET_COMPARE.json`, `PYTEST.log`, `PYTEST_RED.log`, `DDP_SMOKE.log` |
| C4 | no Stage2/SID/admission/Stage3/Stage4/R2; issue closed | filesystem + closing comment |

## Failure semantics

Any numeric defect is repaired in the tree with a regression test; constants remain the frozen
issue572/729 values plus the derived `cap` and robust scale. No tuning, no seed repetition.
