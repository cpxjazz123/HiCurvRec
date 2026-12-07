# Issue #808 contract — K_geo v16 on graphrecip: gated s_abs, tanh balance, v9 limit (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue808/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (file-by-file) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq` |
| graph | `assets/behavior_graph_2018/forward.npz`, motif `GR.reciprocal_adjacency` |
| calibration | `results/research/issue729/motif_recip_mixed_coords.npz` (sha256 `901f4a83…`) |
| calibration values | `c = [-0.9943333268, -0.9941499233, 0.4974428117, 0.1854707003]`, `g = 0.4682784543`, `rho = 5.2478`, `alpha = 0.07502`, `gate = 0.99999999` |
| model | `model/*.py` byte-identical to the copy source |
| references | v11 wedge/m4, v13 m3, v15 and v9 recip targets |

## Mechanism (one analytic formula for four motifs)

```
gate    = 1 - exp(-max(rho-1, 0)^2)                  rho = negative_mass / A_ref
alpha   = rho * exp(1 - rho)                         v14 regime weight
abs_w   = 2.0 * (1 - gate)                           gated s_abs weight
lw      = 0.2 + 0.8 * gate                           gated local weight
z       = abs_w s_abs + 0.5 s_global + lw s_local    s_local: signed w=c/Σ|c|
z_bal   = z - q50(z);  u = z_bal / ((q75-q25)/1.349)
f_bal   = cap u/(cap+|u|)                            cap = WEDGE_GAIN_REF/g
amp     = (1-gate) f_bal + gate tanh(z)              gate-selected balanced amplitude
m_asym  = clip(-0.2781295756934051 + 0.26995379986688933 z, -4.513937995365573, 0.505098691380538)
m       = (1-alpha) amp + alpha m_asym
K       = exp(g_eff m),  g_eff = g clip(‖c‖/‖c_ref‖, 0, 1)
```

At `rho ≤ 1` (graphwedge/graphm3/graphm4) the gate is exactly 0, so the formula reduces to v15 (and
thus v11/v13); at graphrecip the gate is 1, `z` becomes the v9 score `0.5 s_global + s_local` and the
amplitude becomes `tanh(z)`. No new fitted constant; no motif branch, lookup, `K_-·K_+` or `+1` head.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis: v16 vs v9/v15 (recip), v13 (m3), v11 (wedge/m4): kernel distributions, Pearson/Spearman, rank-32 Procrustes; wedge/m3/m4 `< 0.05`; recip Pearson `> 0.90` and Procrustes vs v9 `< 0.15` | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `diagnose.py` |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen input SHA, sidecar keys | `PROVENANCE.json`, `PROVENANCE.log`, `target_identity.json` |
| C3 | target + identity + sidecar; full pytest (zero-curvature bit equality, `c→0`, `g→0+`, positive/mixed, self-loop, motif control, unsorted CSR, gradcheck, zero weight, amplitude-gate consistency); real `world_size=4` DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `PYTEST_RED.log`, `DDP_SMOKE.log` |
| C4 | no training; evidence under `results/research/issue808/`; issue closed | filesystem + closing comment |

## Failure semantics

Numeric defect → repair in the tree with a regression test. Constants are the frozen values plus
`A_ref`; no tuning, no seed repetition.
