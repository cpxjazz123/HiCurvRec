# Issue #826 contract (Part 1: diagnosis + mechanism; training forbidden)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq`.
Issue body sha256: `247dee491d4c8739cb3210b930d2f6b50871fd1744f0c928a9089117fc198292`.
Infra mode: **FROZEN** — mechanism, target and tests only; no Stage2/3/4/R2.

## Mechanism change (v18 → v20)

`#823` refuted the amplitude-cap repair and identified the score composition as the
dominant v18-vs-v9 difference. v20 introduces a continuous, curvature-anisotropy-driven
transition on the **score composition and the balanced amplitude**:

```
a(c) = std(|c|) / mean(|c|)
w    = clip((a - TRANSITION_LOW) / TRANSITION_WIDTH, 0, 1)
z    = [2.0 (1-gate) (1-w)] s_abs + 0.5 s_global
       + [(1-w)(0.2 + 0.8 gate) + w·1.0] s_local
f_blend = (1-w) f_bal(cap) + w tanh(z),      cap = WEDGE_GAIN_REF/g
amp_bal = (1-gate) f_blend + gate tanh(z)
m       = (1-alpha) amp_bal + alpha m_asym
K       = exp(g_eff m)
```

At `w = 0` this is exactly v18; at `w = 1` the score is the v9 composition
`0.5 s_global + 1.0 s_local` and the amplitude is `tanh`, i.e. the #773/#774 kernel.
`gate`, `alpha`, the asymmetric envelope and the constant `0.5 s_global` are unchanged.
No motif branch, no lookup, no refit.

## Falsifiable predictions

| motif | prediction |
|---|---|
| graphwedge | Procrustes vs v11 #786 `< 0.05` |
| graphm4 | Procrustes vs v11 #788 `< 0.05` |
| graphm3 | Procrustes vs v13 #797 `< 0.05` (must not collapse to ~0.348) |
| graphrecip | Procrustes vs v18 #818 `< 0.05` |
| graphffl | Procrustes vs #774 v9 `< 0.03` and `K_min > 0.78` |

If the probe shows that no constant-free continuous gate satisfies all five, the
`DIAGNOSIS.md` must record the measured Pareto frontier and the incompatibility honestly.

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | `DIAGNOSIS.md`: v20 vs v18/v19/#774 (graphffl) and the four frozen references; kernel distributions, Pearson/Spearman, RANK=32 Procrustes |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest incl. zero-curvature, continuity, both signs, self-loop, same-degree, unsorted CSR, gradcheck, zero weight, five-motif branchless consistency; world_size=4 DDP smoke; evidence in `results/research/issue826/`; close |
