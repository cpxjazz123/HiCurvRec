## Part 1 complete — v11 mechanism ported to graphm4, no training

**INFRA_MODE = FROZEN.** The issue forbids Stage2/SID/Stage3/Stage4/R2; none was run. Only the
candidate tree and `results/research/issue787/` were written.

**Copy and modules.** `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq` was copied file-by-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`; `model/*.py` is byte-identical
(`PROVENANCE.json`: `model_diff: []`). Added `curvdiff_m4.py` (the #550/#553 block manifold
distances), `zero_diag.py` (explicit diagonal zeroing), `geokernel_v11_m4.py` and its test;
`graphcoord.py` keeps every m4 frozen constant and gains only the stable canonicalising
`truncated_svd` (+ `DEGENERATE_RTOL`); `train_rqvae.py` is rewired to the kernel identity.

**Mechanism (identical to graphwedge v11, no refit).**

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295756934051 + 0.26995379986688933 z,
             -4.513937995365573, 0.505098691380538)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1);  K = exp(g_eff · m(z))
```

Bound to `issue553/motif_m4_curvdiff_coords.npz` (sha `b04467a7…`) and
`curvdiff_stats.json` (sha `9dff8c04…`): curvatures `[0.060445, 0.308802, 0.069431, 0.515110]`,
`g = 0.11637523745540235`, `‖c_ref‖ = 0.6075941550`. No lookup, no motif branch, no double-kernel
product, no `+1` head; the constants are pinned by a unit test.

**Target and verification.** Target `results/research/issue787/graphm4_geokernel_v11_coords.npz`
sha256 `c56094b4…`, digest `fceb7296…`, 9,754 valid nodes, 786,506 directed motif entries; kernel
`[0.768711, 1.052848]`, q25/q50/q75 `0.91636/0.93800/0.97229`, mean `0.946326`, enhanced `13.16%`
/ damped `86.84%`; identity `bbc5284d…`, sidecar `1432006c…`. A rebuild reproduces the same
sha256, and a unit test recomputes the kernel field against the identity with drift `0.0` (1e-12).
Procrustes of the kernel target onto the frozen #553 coordinates is `0.33793` (scale `0.94122`) —
recorded as a diagnostic, not a gate.

**Hard constraints.** `‖c‖ = 0` or `g = 0` ⇒ `K ≡ 1` and the build takes the
`GM4.build_arrays(graph, ids)` branch bit-identically; `K(+c) = K(−c)` exactly and
`|K(±1e-6·c) − 1| < 1e-5`; mixed-sign and all-positive curvatures bounded by
`exp(g_eff·[−4.51394, 0.50510])`; zero diagonal, symmetric, strictly positive weights; same-degree
topology control (two C4s vs C8) shows the motif difference.

**Tests and smoke.** Red-before-green: `4 failed / 49 passed` before the target existed
(`PYTEST_RED.log`); after the build **`53 passed`** (`PYTEST.log`). 4-rank gloo smoke:
**`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (`DDP_SMOKE.log`).

**No training.** No `_runs/*graphm4_geokernel_v11*`, no run directory in the candidate tree, no
`results/stage3_T5Train/*graphm4_geokernel_v11*`.

Evidence: `results/research/issue787/{CONTRACT,RUN_LOG,VERDICT}.md`, `PROVENANCE.json`,
`BUILD_TARGET.log`, `TARGET_COMPARE.json`, `graphm4_geokernel_v11_identity.json`, `PYTEST.log`,
`DDP_SMOKE.log`, tree `target_identity.json`. Commit pushed; closing per the issue's
"将审计/校验结果写入 results/research/issue787/ 并关闭本 Issue". The Stage2/3/4 run for the m4
migration needs the second-segment authorization issue.
