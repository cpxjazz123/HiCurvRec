# Issue #823 — `K_geo v19`: low-end repair search on `graphffl` (5/5)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq` (Part 1 only; no training).
Evidence: `PROBE.json`/`PROBE_B.json`/`PROBE_C.json` (+ logs) are the design search;
`DIAGNOSIS.json`/`DIAGNOSIS.log` are the final v19 measurements; target
`results/research/issue823/graphffl_geokernel_v19_coords.npz` sha256
`871e05e73b30fd2228f53eca83669c7769559f72205f9fd35032e8e2f70c4267`, digest
`07fa9f9c5d186e3a7979c5c99000e62e7be8d8d9c3ffe13414135bb2dc97ee33`, valid 6,883.

## Starting point (#822)

`v18` on FFL: `K_min = 0.6873`, `K_max = 1.1789`; `#774` v9: `K_min = 0.8203`.
Target Procrustes v18 vs v9 = `0.0583`; field Pearson `0.9650`, Spearman `0.9973`.
Stage3 #822: 2,306 hits, `L2|L1 = 0.3107` (lowest of the five motifs), `L3|L2 = 0.8410`.

## Design search (three pre-registered families)

All candidates keep the v18 score, gate, alpha and the positive side of the balanced map;
only the balanced branch is modified. Fidelity is the RANK=32 target Procrustes against the
frozen motif references.

### Family A — asymmetric negative cap (`cap_neg` replacing `cap` on the negative side)

| mode | `cap_neg` | m3 Procrustes | ffl vs v9 Procrustes | ffl `K_min` |
|---|---|---:|---:|---:|
| v18 | `cap` | 0.0081 | 0.0583 | 0.6873 |
| half | `cap/2` | **0.3480** | 0.0709 | 0.823 |
| sqrt | `sqrt(cap)` | **0.3477** | 0.0581 | 0.765 |
| pow25 | `cap^0.25` | **0.3480** | 0.0638 | 0.798 |
| unit | `1` | **0.3483** | 0.0721 | 0.826 |

The cap-only family is refuted: **any** material cap change breaks the m3 target
(Procrustes 0.008 → 0.348) while the ffl target does not improve (the best is 0.0581,
identical to v18). The m3 kernel field stays highly correlated (Pearson 0.993–0.997,
Spearman 1.0000), so the blow-up is the rank-32 diffusion target's sensitivity to a
bulk weight change, not a kernel-shape failure.

### Family B — blend with the v9 `tanh` amplitude, weight `β`

`f_blend = (1−β)·f_bal(cap) + β·tanh(z)`; `β` from the curvature gain or anisotropy.

| mode | m3 | m4 | ffl vs v9 | ffl `K_min` |
|---|---:|---:|---:|---:|
| v18 | 0.0081 | 0.0425 | 0.0583 | 0.6873 |
| tanh (β=1) | **0.3487** | 0.0385 | 0.0672 | 0.820 |
| β=g | **0.3475** | 0.0421 | 0.0490 | 0.712 |
| β=a (anisotropy) | **0.3475** | 0.0405 | 0.0463 | 0.724 |
| β=g² | 0.0119 | 0.0425 | 0.0561 | 0.692 |

Full tanh does not reproduce the v9 target (the v18 score differs), and any blend
strong enough to move ffl (β≈0.16–0.3) breaks m3. The m3 fidelity cliff lies between
β = 0.026 (`0.0119`) and β = 0.161 (`0.3475`).

### Family C — curvature-anisotropy blend, `β = clip((std(|c|)/mean(|c|))^p, 0, 1)`

| power | m3 | m4 | ffl vs v9 | ffl `K_min` |
|---|---:|---:|---:|---:|
| v18 | 0.0081 | 0.0425 | 0.0583 | 0.6873 |
| p = 1.5 | **0.3475** | 0.0406 | 0.0505 | 0.707 |
| p = 2 | **0.0116** | **0.0408** | **0.0538** | **0.6977** |
| p = 3 | 0.0087 | 0.0410 | 0.0569 | 0.690 |

## Chosen v19: anisotropy-squared blend

```
beta = clip( (std(|c|) / mean(|c|))^2 , 0, 1 )
f_bal = cap * u / (cap + |u|),      cap = WEDGE_GAIN_REF / g
f_blend = (1 - beta) * f_bal + beta * tanh(z)
amp_bal = (1 - gate) * f_blend + gate * tanh(z)
m = (1 - alpha) * amp_bal + alpha * m_asym
K = exp(g_eff * m)
```

`beta` is continuous, uses only the curvature vector, has no fitted constant, no
motif branch and no lookup. On FFL `beta = 0.0847`; on m3 `beta = 0.0237`; on m4
`beta = 0.624` (m4 is insensitive to the change; Procrustes 0.0425 → 0.0408).

## Final v19 measurements (`DIAGNOSIS.json`)

| motif | v19 kernel [min, max], mean | reference | Procrustes vs reference | threshold |
|---|---|---|---:|---:|
| graphwedge | [0.1606, 1.1606], 0.6714 | v11 #786 | **0.0435** | <0.05 PASS |
| graphm3 | [0.7009, 1.1695], 0.9872 | v13 #797 | **0.0116** | <0.05 PASS |
| graphm4 | [0.8516, 1.1478], 1.0101 | v11 #788 | **0.0408** | <0.05 PASS |
| graphrecip | [0.6261, 1.5967], 1.0706 | v18 #818 | **0.0000** | <0.05 PASS |
| graphffl | [0.6977, 1.1821], 0.9875 | v18 #822 | 0.0079 | — |
| graphffl | — | v9 #774 | **0.053785** (v18: 0.058336) | "significant" **NOT MET** |

FFL field v19 vs v9: Pearson `0.971738`, Spearman `0.997316`, `K_min 0.6977 vs 0.8203`
(deviation `0.1227`, v18 deviation `0.1331`). The improvement is real but marginal:
Procrustes −0.004551, `K_min` +0.0104.

## Why the strong repair is not reachable in this family

1. The v18-vs-v9 gap is **not only the amplitude**; the v18 score uses
   `2.0·s_abs + 0.5·s_global + 0.2·s_local`, while v9 uses `0.5·s_global + 1.0·s_local`.
   Even the full v9 `tanh` amplitude on the v18 score gives FFL Procrustes `0.0672`,
   worse than v18 — the score composition dominates.
2. The m3 target is a knife-edge under bulk weight changes: a kernel field with Pearson
   `0.993` vs v13 already gives Procrustes `0.348`. Keeping m3 below `0.05` requires
   the m3 field to stay within a fraction of a percent of v18, which caps `beta_m3`
   below ~0.03.
3. FFL and m3 are both all-positive; their curvature vectors differ only by
   anisotropy (`0.305` vs `0.159`) and gain (`0.198` vs `0.161`). Any smooth
   parameter-free function of those quantities that lifts the FFL low end enough to
   approach v9 also lifts m3 beyond its fidelity cliff. Reaching both thresholds needs a
   regime gate tuned between the two curvature vectors, i.e. a fitted transition, which
   the issue forbids ("无参曲率尺度", no motif branch).

This is a **negative Part-1 result for the low-end-repair hypothesis**: the proposed
repair cannot be strengthened without breaking the frozen m3 target. The v19 candidate
is the feasible frontier under the stated constraints; its ffl target improvement is
marginal, not the requested significant reduction.

## Hard constraints (v19 implementation)

- zero curvature / zero gain: `K ≡ 1` exact and `build_target` bitwise `GF.build_arrays`
  (`test_zero_curvature_*`);
- `c → 0`, `g → 0+` continuous (`test_kernel_is_continuous_*`);
- directed invariants: `K>0` finite, self-loops removed, stored CSR order preserved
  (`test_directed_adjacency_keeps_the_stored_entry_order`), asymmetry retained;
- five-motif branchless rule: one formula, `beta` from the curvature vector only; no
  motif branch, no `.npz` lookup, no `K_-·K_+`, no `+1` head (`test_no_motif_branch_*`,
  `test_five_motif_unified_regimes`).
