## Part 1 complete — curvature-adaptive K_geo v12 on graphm3, no training

**INFRA_MODE = FROZEN.** The issue forbids Stage2/SID/Stage3/Stage4/R2; none was run. Only the
candidate tree and `results/research/issue794/` were written.

**Mechanism (one continuous formula, no branch).**

```
alpha = clip( Σ relu(-c)/Σ|c| / A_ref, 0, 1 ),   A_ref = 0.1418421284 (frozen wedge calibration)
scale = (1-alpha) q50(D_full) + alpha q25(D_full)
z     = 2 (1-(D/scale)^2) + 0.5 (1-mean r) + 0.2 Σ (|c|/Σ|c|)(1-r)
m     = (1-alpha) z/(1+|z|) + alpha clip(a + b z, L, H)
K     = exp( g·clip(‖c‖/‖c_ref‖,0,1) · m )
```

All-positive curvature ⇒ `alpha=0` ⇒ the v7 balanced kernel; negative-curvature mass at the wedge
calibration ⇒ `alpha=1` ⇒ the v11 asymmetric kernel. The regime weight is continuous in `c`
(monotone over the m3→wedge path, max one-step change `< 0.05`); `‖c‖=0`/`g=0` returns exact ones
and the build takes `GM3.build_arrays` bit-identically. No lookup, no motif branch, no
double-kernel product, no `+1` head.

**Diagnosis (cross-motif fidelity).** On the frozen calibrations: graphm3 vs the v7 target
Procrustes **`1.2e-15`** (field max abs `0.0`, `alpha=0`); graphwedge vs the v11 target Procrustes
**`0.0`** (field max abs `2.2e-13`, `alpha=1`); graphm4 (all-positive, diagnostic) Procrustes
`0.246`. Both required residuals are far below the `0.05` threshold — one formula reproduces both
reference fields to machine precision.

**Target and verification.** Target `results/research/issue794/graphm3_geokernel_v12_coords.npz`
sha256 `7a56959f…`, digest `a0955d49…` (identical digest to the v7 target), 7,852 valid nodes,
146,894 directed triangle entries; kernel `[0.855169, 1.123861]`, q25/q50/q75
`0.90783/0.98543/1.07575`, mean `0.990809`, enhanced `47.61%` / damped `52.39%`; `negative_mass 0`,
`asymmetry 0`; identity `6b267f45…`, sidecar `e7ac98f3…`; Procrustes vs v7 `1.2e-15`.
Red-before-green `4 failed / 53 passed` → **`59 passed`**; 4-rank gloo smoke `DDP_OK world=4`.

**Implementation finding (important for the audit trail).** `GM3.triangle_adjacency` returns an
**unsorted** CSR, unlike the wedge and square motifs. The earlier v11 graphm3 candidate
(`#791`/`#792`) sorted a copy after computing the block rows, which attaches kernel weights to the
wrong columns, so its `2,297` result measured a permuted field rather than the intended v11-m3
kernel; graphwedge (`#786`) and graphm4 (`#788`) motifs are sorted and unaffected. v12 applies the
weights in the stored order and pins that with a regression test. This does not affect v12's own
fidelity evidence (its target reproduces the v7 reference to `1.2e-15`).

**No training.** No `_runs/*graphm3_geokernel_v12*`, no run directory in the candidate tree, no
`results/stage3_T5Train/*graphm3_geokernel_v12*`.

Evidence: `results/research/issue794/{DIAGNOSIS,CONTRACT,RUN_LOG,VERDICT}.md`, `DIAGNOSIS.json`,
`PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`,
`graphm3_geokernel_v12_identity.json`, `PYTEST.log`, `DDP_SMOKE.log`, tree `target_identity.json`.
Commit pushed; closing per the issue's write-up-and-close clause. The Stage2/3/4 run for v12 needs
the second-segment authorization issue.
