## Part 1 complete — v11 mechanism ported to graphm3 (triangle motif), no training

**INFRA_MODE = FROZEN.** The issue forbids Stage2/SID/Stage3/Stage4/R2; none was run. Only the
candidate tree and `results/research/issue791/` were written.

**Copy and modules.** `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v11_rq` was copied file-by-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `model/*.py` is byte-identical
(`PROVENANCE.json`: `model_diff: []`). Added `curvdiff_m3.py` (its distance primitives hash
identically to the m4 module), `zero_diag.py`, `geokernel_v11_m3.py` and its test; `graphcoord.py`
keeps every m3 frozen constant (including the #488 target hashes) and gains only the stable
canonicalising `truncated_svd` (+ `DEGENERATE_RTOL`); `train_rqvae.py` is rewired to the kernel
identity.

**Mechanism (identical to graphwedge/graphm4 v11, no refit).**

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295756934051 + 0.26995379986688933 z,
             -4.513937995365573, 0.505098691380538)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1);  K = exp(g_eff · m(z));  motif = GM3.triangle_adjacency(graph)
```

Bound to `issue572/motif_tri_curvdiff2_coords.npz` (sha `e8d152d8…`) and `curvdiff_m3_stats.json`
(sha `2b61a6ec…`): curvatures `[0.591746, 0.543259, 0.510909, 0.381336]`, `g =
0.16092168717454267`, `‖c_ref‖ = 1.0255434117`. No lookup, no motif branch, no double-kernel
product, no `+1` head; the constants are pinned by a unit test.

**Target and verification.** Target `results/research/issue791/graphm3_geokernel_v11_coords.npz`
sha256 `dbb89d94…`, digest `56e9af76…`, 7,852 valid nodes (exactly the #572 calibration mask),
146,894 directed triangle entries; kernel `[0.483652, 1.071741]`, q25/q50/q75
`0.83946/0.91173/0.96319`, mean `0.891380`, enhanced `8.10%` / damped `91.90%`; identity
`44a83651…`, sidecar `e9385d82…`. A unit test recomputes the kernel field against the identity with
drift `0.0` (1e-12). Procrustes of the kernel target onto the frozen #572 m3 coordinates is
`0.39539` (scale `0.91851`) — diagnostic only.

**Hard constraints.** Zero curvature ⇒ `K ≡ 1` and the `GM3.build_arrays(graph, ids)` branch
bit-identically; `K(+c) = K(−c)` exactly and `|K(±1e-6·c) − 1| < 1e-5`; mixed-sign and all-positive
curvatures bounded by `exp(g_eff·[−4.51394, 0.50510])`; zero diagonal, symmetric, strictly
positive weights; same-degree control (two triangles vs a hexagon) shows the motif difference.

**Tests and smoke.** Red-before-green: `3 failed / 53 passed` before the target existed
(`PYTEST_RED.log`); after the build **`56 passed`** (`PYTEST.log`). 4-rank gloo smoke:
**`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (`DDP_SMOKE.log`).

**No training.** No `_runs/*graphm3_geokernel_v11*`, no run directory in the candidate tree, no
`results/stage3_T5Train/*graphm3_geokernel_v11*`.

Evidence: `results/research/issue791/{CONTRACT,RUN_LOG,VERDICT}.md`, `PROVENANCE.json`,
`BUILD_TARGET.log`, `TARGET_COMPARE.json`, `graphm3_geokernel_v11_identity.json`, `PYTEST.log`,
`DDP_SMOKE.log`, tree `target_identity.json`. Commit pushed; closing per the issue's
"将审计/校验结果写入 results/research/issue791/ 并关闭本 Issue". The Stage2/3/4 run for the m3
migration needs the second-segment authorization issue.
