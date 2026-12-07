## Part 1 complete — v11 diagnosis + lookup-free analytic kernel, no training

**INFRA_MODE = FROZEN.** The issue forbids Stage2, SID admission, Stage3, Stage4 and R2; none was
run. Only the candidate tree and `results/research/issue785/` were written.

**Diagnosis (`FIT.json`, 230,728 edges on the frozen #572 calibration).** v10's field mismatch is
two-fold: (a) its score uses signed block weights `c/Σ|c|` at weight `1.0`, while the v5
composition `|c|/Σ|c|` at `0.2` correlates `0.99979` Pearson / `1.0` Spearman with the frozen
transfer `ln K_v5/g` (v10: `0.99756` / `0.99248`); (b) v10 pins `m(0)=0` with `τ=3`, but the
calibrated transfer spans `[-4.5139, 0.5051]`, median `-0.7346`, with its neutral crossing at the
`92.71` percentile.

**Mechanism (`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq`).**

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295757 + 0.2699537999 z, -4.5139379954, 0.5050986914)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1)
K     = exp(g_eff · m(z))
```

`a, b` are the least-squares line of the calibrated transfer on the v5 score; `L, H` are that
transfer's extremes. No lookup table, no motif branch, no double-kernel product, no `+1` head.
`‖c‖=0` or `g=0` returns exact ones and `build_target` is bit-identical to `GW.build_arrays`;
`g_eff` makes the kernel continuous at `c=0` for both signs (`K(+c)=K(-c)` exactly,
`|K(±1e-6 c)−1| < 1e-5`), and equals `g` exactly on the frozen calibration.

**Target and comparison.** `results/research/issue785/graphwedge_geokernel_v11_coords.npz`
sha256 `ecb222c6…`, content digest `8573a153…`, 9,913 valid nodes, kernel
`[0.16064, 1.16742]`, mean `0.67124`; sidecar `target_identity.json` (`e6326888…`).
Procrustes onto the v5 target: **`0.06340`** (scale `0.99799`) versus v10's `0.38531` — 6.1×
smaller; `0.0%` of edges >10% apart and `98.35%` sign agreement (v10: `65.9%` / `85.2%`).

**Candidate evidence (why affine, not logistic).** Every map that fixes the marginals produces a
*worse* target: anchor logistic `7.77%` enhanced → Procrustes `0.4156`; cubic-logistic `7.36%` →
`0.4236`; envelope-pinned `7.29%` → `0.3921`. The affine transfer gives enhanced `5.65%`, `q50
0.7466`, `mean 0.6712` and Procrustes `0.0634`. The issue's `enhanced_share 7–10%` band is
therefore the one target not met; forcing it contradicts the issue's own "residual significantly
below 0.385" requirement, so the deviation is recorded (`CANDIDATES.json`, `VERDICT.md`) instead
of trading away the training target (H13).

**Verification.** Red-before-green: `6 failed, 49 passed` while the target did not exist
(`PYTEST_RED.log`); after the build **`55 passed in 6.76 s`** (`PYTEST.log`). `model/*.py`
byte-identical to `graphcoord/TIGER_2018_graphwedge_rq/model` and to
`baseline/TIGER_2018_graphcoord_rq/model` (the literal `baseline/model/*.py` path does not exist;
the three baseline trees differ, and the graph-coordinate lineage is the one this kernel extends —
`PROVENANCE.json` records both comparisons). 4-rank gloo smoke:
**`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (`DDP_SMOKE.log`).

**No training.** No `_runs/*v11*`, no run directory in the candidate tree, no
`results/stage3_T5Train/*v11*`; no recall number was produced or tuned against.

Evidence: `results/research/issue785/{DIAGNOSIS,CONTRACT,RUN_LOG,VERDICT}.md`, `FIT.json`,
`CANDIDATES.json`, `CUBIC.json`, `TARGET_COMPARE.json`, `PROVENANCE.json`,
`graphwedge_geokernel_v11_identity.json`, `PYTEST.log`, `DDP_SMOKE.log`, tree
`target_identity.json`. Commit pushed; closing per the issue's "将诊断与审计结论写入
results/research/issue785/ 并关闭本 Issue". H14 (does the v11 target clear 2,451?) is UNTESTED by
design and needs the second-segment run issue.
