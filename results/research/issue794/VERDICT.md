# Issue #794 verdict — curvature-adaptive K_geo v12 on graphm3 (no training)

**INFRA_MODE = FROZEN.** Implementation-only; no Stage2/SID/Stage3/Stage4/R2. No parameter was
refit: the constants are the v7/v11 documented values plus the calibration-derived asymmetry
reference.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | diagnosis: v12 vs v7 (m3) and v11 (wedge, m4); kernel distributions, >10% divergence, sign agreement, Procrustes; m3-v7 and wedge-v11 `< 0.05` | m3 `alpha=0`, Procrustes **1.2e-15**, field max abs `0.0`; wedge `alpha=1`, Procrustes **0.0**, field max abs `2.2e-13`; m4 (diagnostic) `alpha=0`, Procrustes `0.246` | `DIAGNOSIS.md`, `DIAGNOSIS.json` sha256 `03938a98…` | PASS |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff | copied from `graphcoord/TIGER_2018_graphm3_rq`; `model_diff_vs_copy_source: []`; added `curvdiff_m3.py`, `zero_diag.py`, `geokernel_v12_m3.py`, its test, sidecar; changed `graphcoord.py` (stable SVD + `DEGENERATE_RTOL`) and `train_rqvae.py`; calibration coords `e8d152d8…`, stats `2b61a6ec…` | `PROVENANCE.json` sha256 `f79b7c13…` | PASS |
| C3 | target + identity + sidecar; full pytest (zero-curvature bit equality, `c→0` continuity, positive/mixed compatibility, self-loop removal, same-degree control, gradcheck, zero weight, cross-motif no-branch consistency); 4-rank DDP smoke | target `7a56959f…` (digest `a0955d49…`, identical to the v7 target's digest), 7,852 valid, 146,894 directed triangle entries; kernel `[0.855169, 1.123861]`, q25/q50/q75 `0.90783/0.98543/1.07575`, mean `0.990809`, enhanced `47.61%` / damped `52.39%`; `negative_mass 0.0`, `asymmetry 0.0`; Procrustes vs v7 `1.2e-15`; **59 passed**; `DDP_OK world=4` | `BUILD_TARGET.log` sha256 `2621fa8b…`, `TARGET_COMPARE.json` sha256 `70ba11c9…`, identity `6b267f45…`, sidecar `e7ac98f3…`, `PYTEST.log` sha256 `854ff51c…`, `DDP_SMOKE.log` sha256 `18dde6e7…` | PASS |
| C4 | evidence under `results/research/issue794/`, close, no training | all evidence present; no `_runs/*graphm3_geokernel_v12*`, no run directory in the tree, no `results/stage3_T5Train/*graphm3_geokernel_v12*` | filesystem check | PASS |

## Mechanism

```
alpha = clip(Σ relu(-c)/Σ|c| / A_ref, 0, 1),  A_ref = 0.1418421284
scale = (1-alpha) q50 + alpha q25;  f_bal = z/(1+|z|);  m_asym = clip(a+bz, L, H)
m = (1-alpha) f_bal + alpha m_asym;  K = exp(g_eff m)
```

`alpha` is continuous in `c` (monotone over the m3→wedge interpolation, max one-step change
`< 0.05`), zero for all-positive manifolds and one at the wedge calibration. No motif branch, no
lookup, no double-kernel product, no `+1` head. At the m3 calibration `alpha = 0` and the field is
the v7 balanced kernel to machine precision; at the wedge calibration `alpha = 1` and it is the
v11 asymmetric kernel (max field difference `2.2e-13`). `‖c‖ = 0` or `g = 0` returns exact ones
and the build takes `GM3.build_arrays` bit-identically.

## Implementation finding (recorded for the next audit)

`GM3.triangle_adjacency` returns an **unsorted** CSR. Applying weights after re-sorting a copy
attaches them to the wrong columns; v12 applies them in the stored order and a regression test
pins that requirement. Consequently the earlier v11 **graphm3** measurement (`#791`/`#792`,
`2,297`) ran a permuted weight field, so its FAIL is not a valid measurement of the intended v11
m3 kernel; the graphwedge and graphm4 motifs are sorted and were unaffected. This does not block
v12: its own target reproduces the v7 reference to `1.2e-15`.

## Knowledge increment

- One analytic curvature-adaptive rule reproduces both the balanced (all-positive) and asymmetric
  (mixed-sign) reference fields to machine precision, so the v11/v7 split can be resolved by the
  manifold curvature rather than by a motif switch.
- The kernel's regime weight is a calibration-derived continuous scalar; the only remaining
  question — whether the balanced regime lifts graphm3 recall — needs the second-segment run.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, continuity, identity-bound trainer; no stub).
2. Necessary tests executed — **yes**, 59 passed with logs; 4-rank smoke exit 0.
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; only the candidate tree and issue evidence written).
5. Remaining executable task in this issue — **none**.

Result: **COMPLETED**.
