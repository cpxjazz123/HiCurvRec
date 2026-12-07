# Issue #802 contract — K_geo v14 on graphrecip: heavy-negative-mass fix and four-motif kernel (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue802/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (file-by-file; not `_archive/`, not `graphcoord_curvature/`) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq` |
| graph | `assets/behavior_graph_2018/forward.npz` (sha256 `775f99b7…`), motif `GR.reciprocal_adjacency` |
| calibration | `results/research/issue729/motif_recip_mixed_coords.npz` (sha256 `901f4a83…`, digest `5e4c4541…`) |
| calibration values | `c = [-0.9943333268, -0.9941499233, 0.4974428117, 0.1854707003]`, `g = 0.4682784543`, `rho = 5.248`, `alpha = 0.07502` |
| model | `model/*.py` byte-identical to the copy source (verified in `PROVENANCE.json`) |
| references | v11 wedge target, v13 m3 target, v11 m4 target, v13/v9 recip targets |

## Mechanism (one analytic formula for four motifs)

```
rho    = negative_mass / A_ref                      A_ref = 0.1418421284
alpha  = rho * exp(1 - rho)                         0 at rho=0, 1 at rho=1, decays beyond
r_k    = (d_k / sigma_k)^2
D_full = sqrt(sum_k d_k^2)
scale  = (1-alpha) q50(D_full) + alpha q25(D_full)
z      = 2.0 (1-(D_full/scale)^2) + 0.5 (1-mean r_k) + 0.2 sum_k (|c_k|/sum|c|)(1-r_k)
u_bal  = (z - q50(z)) / ((q75(z)-q25(z))/1.349)
f_bal  = cap u_bal / (cap + |u_bal|)                cap = WEDGE_GAIN_REF / g
m_asym = clip(-0.2781295756934051 + 0.26995379986688933 z, -4.513937995365573, 0.505098691380538)
m      = (1-alpha) f_bal + alpha m_asym
g_eff  = g clip(‖c‖/‖c_ref‖, 0, 1)                  c_ref = the motif's own frozen calibration norm
K      = exp(g_eff m)
```

No new fitted constant. No motif branch, no lookup, no `K_-·K_+`, no `+1` head. Weights follow the
stored CSR order of `GR.reciprocal_adjacency` (no `sort_indices()` after the block distances).

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis: v14 vs v13/v9 (recip), v13 (m3), v11 (wedge), m4 informational: kernel distributions, enhanced_share, rank-32 Procrustes; wedge and m3 `< 0.05`; recip leaves the collapse | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `diagnose.py` |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen input SHA, sidecar keys | `PROVENANCE.json`, `PROVENANCE.log`, `target_identity.json` |
| C3 | target + identity + sidecar with K distribution, alpha, zero drift; full pytest (zero-curvature bit equality, `c→0`, `g→0+`, positive/mixed, self-loop, motif control, unsorted CSR, gradcheck, zero weight, four-motif consistency); real `world_size=4` DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `PYTEST_RED.log`, `DDP_SMOKE.log` |
| C4 | no training; evidence under `results/research/issue802/`; issue closed | filesystem + closing comment |

## Failure semantics

Numeric defect → repair in the tree with a regression test. The constants are frozen issue572/729/553
values plus `A_ref` and the derived `cap`/robust scale; no tuning, no seed repetition.
