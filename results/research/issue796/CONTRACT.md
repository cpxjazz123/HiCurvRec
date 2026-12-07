# Issue #796 contract — widened balanced-branch K_geo v13 on graphm3 (no training)

**INFRA_MODE = FROZEN.** Only the candidate tree, its tests and `results/research/issue796/` are
written. No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Locked inputs

| item | value |
|---|---|
| copy source | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` (file-by-file; not `_archive/`, not `graphcoord_curvature/`) |
| candidate | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq` |
| calibration | `results/research/issue572/motif_tri_curvdiff2_coords.npz` (sha256 `e8d152d8…`, digest `8236a835…`) + `curvdiff_m3_stats.json` |
| calibration values | `c = [0.591745913028717, 0.5432589650154114, 0.5109094381332397, 0.3813362121582031]`, `g = 0.16092168717454267`, `alpha = 0` |
| motif | `GM3.triangle_adjacency(graph)` |
| references | v12 m3 target (`issue794`), v11 m3 kernel (`TIGER_2018_graphm3_geokernel_v11_rq`), v11 wedge target (`issue785`) |
| model | `model/*.py` byte-identical to the copy source (verified in `PROVENANCE.json`) |

## v13 mechanism (one continuous analytic formula, no branch)

```
A        = Σ relu(-c_k) / Σ |c_k|             negative-curvature mass fraction
alpha    = clip(A / A_ref, 0, 1)              A_ref = 0.1418421284 (frozen wedge calibration)
scale    = (1-alpha) q50(D_full) + alpha q25(D_full)
z        = 2.0 (1-(D/scale)^2) + 0.5 (1-mean r) + 0.2 Σ (|c|/Σ|c|)(1-r)
s_z      = (q75(z) - q25(z)) / 1.349         robust score scale (Gaussian-consistent IQR)
cap      = g_wedge / g                        g_wedge = 0.40509366091111926 (frozen #572 wedge gain)
f_bal    = cap (z/s_z) / (cap + |z/s_z|)      bounded, saturates at cap
m_asym   = clip(a + b z, L, H)                v11 affine transfer constants (unchanged)
m        = (1-alpha) f_bal + alpha m_asym
g_eff    = g clip(‖c‖/‖c_ref‖, 0, 1)          c_ref = #572 m3 curvatures
K        = exp(g_eff m)
```

- All-positive curvature ⇒ `alpha = 0` ⇒ the widened balanced kernel; saturated log-amplitude
  `g_eff·cap = 0.4051`, the frozen wedge gain, so the all-positive branch reaches the wedge branch's
  unit-amplitude scale.
- `alpha = 1` ⇒ the frozen v11 asymmetric kernel on the raw score, bit-identical in construction;
  measured max field difference on graphwedge `2.15e-13`, Procrustes `2.24e-10 < 0.05`.
- `‖c‖ = 0` or `g = 0` returns exact ones and the target build takes `GM3.build_arrays`
  bit-identically. No motif branch, no lookup, no `K_-·K_+` rewrite, no `+1` head.

## Design derivation (no tuned constants)

`cap = g_wedge/g` equates the balanced branch's saturated log-amplitude with the frozen wedge gain
`0.405094` — the same scale the v11 asymmetric map uses at unit amplitude. `s_z = (q75−q25)/1.349` is the
robust standard deviation of the score on the frozen calibration, the same quantile estimator the kernel
already uses for its joint scale. No new fitted scalar is introduced; both constants are derived from
`issue572` values already frozen.

## Pre-implementation questions (six)

1. **What evidence forces this change?** `#795` v12: 2,187 hits, `L2|L1 = 0.3206` (weakest of the
   comparison set), kernel range `[0.8552, 1.1239]` (std 0.0834) — near-flat, while the v11 m3 kernel
   `[0.4837, 1.0717]` over-damps (mean 0.8914). `#796` asks for a point between them.
2. **Which invariant must not move?** `alpha = 1` (graphwedge) must stay bit-faithful to v11,
   `Procrustes < 0.05`; `model/*.py` zero diff; zero-curvature path bit-identical to `GM3`.
3. **What is the smallest mechanism change?** Only the balanced amplitude map: standardise the score
   robustly and raise the soft-clip cap to `g_wedge/g`. Score composition, regime weight and asymmetric
   map unchanged.
4. **Is the change measurable before training?** Yes: kernel distribution, rank-32 spectrum, effective
   rank and Procrustes on the built targets (`DIAGNOSIS.md`).
5. **What would falsify it?** If the graphm3 kernel stayed within v12's `[0.855, 1.124]` and std did not
   grow, the branch would remain flat; the measured `[0.6975, 1.1653]`, std `0.0980` (+17.4%) falsifies
   the flat hypothesis.
6. **What is out of scope?** Any Stage2/3/4 run, SID export, admission, R2 upload, tuning or seed
   repetition; graph-curvature or Jaccard substitution for `c`.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis v13 vs v12/v11 (m3) and v11 (wedge): kernel min/q25/q50/q75/max/mean/std, rank-32 SVD spectrum, effective rank, Procrustes; wedge `< 0.05`; m3 not flat | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `DIAGNOSIS.log`, `diagnose.py` |
| C2 | baseline git SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff, frozen input SHA, `target_identity.json` keys `path`/`sha256`/`content_digest` | `PROVENANCE.json`, `PROVENANCE.log`, sidecar `target_identity.json` |
| C3 | target + identity + sidecar; full pytest (zero-curvature bit equality, `c→0` continuity, positive/mixed compat, self-loop removal, same-degree control, unsorted-CSR alignment, gradcheck, zero weight, widened-range, cross-motif fidelity); real `world_size=4` DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`, `DDP_SMOKE.log` |
| C4 | no Stage2/SID/admission/Stage3/Stage4/R2; evidence under `results/research/issue796/`; issue closed | filesystem check + closing comment |

## Failure semantics

Numeric defect → repair in the tree and rerun only affected tests. Constants are the documented
v7/v11/issue572 values plus the derived `cap` and robust scale; no refit, no tuning, no seed repetition.
