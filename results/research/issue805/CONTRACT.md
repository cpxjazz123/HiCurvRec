# Issue #805 contract — K_geo v15 on graphrecip: signed curvature block weights (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue805/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (file-by-file) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq` |
| graph | `assets/behavior_graph_2018/forward.npz` (sha256 `775f99b7…`), motif `GR.reciprocal_adjacency` |
| calibration | `results/research/issue729/motif_recip_mixed_coords.npz` (sha256 `901f4a83…`) |
| calibration values | `c = [-0.9943333268, -0.9941499233, 0.4974428117, 0.1854707003]`, `g = 0.4682784543`, `rho = 5.2478`, `alpha = 0.07502` |
| model | `model/*.py` byte-identical to the copy source |
| references | v11 wedge/m4 targets, v13 m3 target, v14/v9 recip targets |

## Mechanism (one analytic formula for four motifs)

```
rho    = negative_mass / A_ref                       A_ref = 0.1418421284
alpha  = rho * exp(1 - rho)                          v14 regime weight
r_k    = (d_k / sigma_k)^2
D_full = sqrt(sum_k d_k^2)
scale  = (1-alpha) q50(D_full) + alpha q25(D_full)
s_abs  = 1 - (D_full/scale)^2
s_glob = 1 - mean r_k
s_loc  = sum_k (c_k / Σ|c|) (1 - r_k)                signed block weights
lw     = 0.2 + 0.8 (1 - exp(-max(rho-1, 0)^2))
z      = 2.0 s_abs + 0.5 s_glob + lw s_loc
u_bal  = (z - q50(z)) / ((q75-q25)/1.349)
f_bal  = cap u_bal / (cap + |u_bal|)                 cap = WEDGE_GAIN_REF / g
m_asym = clip(-0.2781295756934051 + 0.26995379986688933 z, -4.513937995365573, 0.505098691380538)
m      = (1-alpha) f_bal + alpha m_asym
K      = exp(g_eff m),  g_eff = g clip(‖c‖/‖c_ref‖, 0, 1)
```

No new fitted constant. No motif branch, no lookup, no `K_-·K_+`, no `+1` head. Weights follow the
stored CSR order of `GR.reciprocal_adjacency`.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis: v15 vs v9/v14 (recip), v13 (m3), v11 (wedge/m4): kernel distributions, ordering correlations, rank-32 Procrustes; wedge/m3/m4 `< 0.05` | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `diagnose.py` |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen input SHA, sidecar keys | `PROVENANCE.json`, `PROVENANCE.log`, `target_identity.json` |
| C3 | target + identity + sidecar; full pytest (zero-curvature bit equality, `c→0`, `g→0+`, positive/mixed, self-loop, motif control, unsorted CSR, gradcheck, zero weight, four-motif consistency); real `world_size=4` DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `PYTEST_RED.log`, `DDP_SMOKE.log` |
| C4 | no training; evidence under `results/research/issue805/`; issue closed | filesystem + closing comment |

## Failure semantics

Numeric defect → repair in the tree with a regression test. Constants are the frozen values plus `A_ref`;
no tuning, no seed repetition.
