# Issue #827 contract (Part 1: implementation + diagnosis; training forbidden)

Arm: `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq`.
Issue body sha256: recorded in `RUN_LOG.md`.
Infra mode: **FROZEN** — mechanism, target and tests only; no Stage2/3/4/R2.

## Mechanism

The #826 v20 formula is ported unchanged to the undirected graphm4 motif:

```
a(c) = std(|c|)/mean(|c|);  w = clip((a - 0.265)/0.02, 0, 1)
z    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local
f_blend = (1-w) f_bal(cap) + w tanh(z),      cap = WEDGE_GAIN_REF/g
amp_bal = (1-gate) f_blend + gate tanh(z)
K = exp(g_eff [(1-alpha) amp_bal + alpha m_asym])
```

`w=0` is v18; `w=1` is the v9 composition + `tanh`. On graphm4 `a = 0.789` so `w = 1`
(the v9 branch). No refit, no motif branch, no lookup; the frozen #553 calibration and the
`GM4` square-motif adjacency are used unchanged.

## Falsifiable predictions

| check | requirement |
|---|---|
| zero curvature / zero gain | `K ≡ 1` exact and `build_target` bitwise `GM4.build_arrays` |
| `c → 0`, `g → 0+` | continuous to 1 |
| structure | weighted adjacency `K>0`, diagonal zero, `(out-out.T).nnz == 0`, stored CSR order |
| mechanism | one formula, `w` from the curvature anisotropy only; no motif branch/lookup |
| diagnosis | v20 vs v11/v5/#553 kernel distribution, RANK=32 spectrum/effective rank, Procrustes; health assessment without forcing v11 alignment |

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | `DIAGNOSIS.md`: v20(m4) vs v11 (2,340), v5 (2,368), #553 curvdiff (2,313); kernel stats, spectrum/effective rank, Procrustes; health verdict |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest incl. zero curvature, continuity, both signs, self-loop, same-degree, gradcheck, zero weight, five-motif branchless consistency; world_size=4 DDP smoke; evidence; close |
