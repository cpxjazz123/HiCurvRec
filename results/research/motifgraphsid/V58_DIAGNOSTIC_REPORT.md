# MotifGraphSID v58 Diagnostic Report - Head-Detached Residual Spectrum and Conditional Stage3 Bottleneck

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v54/v57
  RQ-VAE/readout-head checkpoints, exported Stage2 SIDs/metrics, Stage3 result JSONs, and
  `results/stage0_build_parquet_2018/valid.parquet` (`sha256=c6d90d58...`, 24,772 rows,
  156,609 transitions, 9,913 supported items, 9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V58_DIAGNOSTIC_HEAD_DETACH_SPECTRUM.json`
  (`sha256=bd2227becbea58bd3e60f8e679577b8e0b5e1cdbd802941e8f48196a26f2eea1`).

## RQ-VAE head/residual spectrum (valid target rows)

| metric | v41 (Huber only) | v54 (residual shared head) | v57 (residual head-detached) |
|---|---:|---:|---:|
| full Huber | 0.008457 | 0.009918 | 0.008493 |
| full cos(p_full,t) | 0.6639 | 0.5943 | 0.6619 |
| cos(p1,t) | 0.5766 | 0.4889 | 0.5732 |
| cos(p_res,t_res) | 0.3863 | **0.4436** | 0.3878 |
| cos(p_res_perp,t_res_perp) | 0.3794 | **0.4275** | 0.3804 |
| residual unit Lorentz distance | 1.2093 | **1.1490** | 1.2082 |
| head effective rank | 16.509 | 21.041 | 16.525 |
| head bias norm | 0.1513 | 0.1894 | 0.1527 |
| residual prediction norm mean | 0.2575 | 0.1469 | 0.2569 |
| level-1 q1 norm mean | 0.2525 | 0.4356 | 0.2514 |
| L1 distinct / L2 prefixes / L3 triples | 138 / 6568 / 9590 | 55 / 3536 / 9263 | 132 / 6404 / 9564 |

Findings:

1. **v57 is geometrically almost identical to v41** (`full cos 0.6619 vs 0.6639`,
   `p1 cos 0.5732 vs 0.5766`, `residual cos 0.3878 vs 0.3863`, head effective rank `16.525 vs
   16.509`, bias norm `0.1527 vs 0.1513`, reference L1 enrichment `7.147 vs 7.149`), because
   detaching `head.weight` removes the only meaningful residual-loss path that changed the shared
   readout in v54. Residual gradients through detached W reach q2/q3/encoder but barely alter the
   model (v41 residual cos 0.3863 -> v57 0.3878).
2. **v54's effect is dominated by shared-head drift**: live `head.weight` raises head effrank
   `16.51 -> 21.04`, raises bias norm `0.151 -> 0.189`, raises q1 norm `0.253 -> 0.436`, collapses
   L1 distinct `138 -> 55`, and raises residual cosine `0.386 -> 0.444`.
3. v57 preserves L1 partition count (`132` vs v41 `138`) but token assignment still changes
   substantially vs v41 (Stage4 v57 vs v41 L1 migration same_fraction `0.2541`, L2 `0.0138`,
   L3 `0.0003`), and Stage3 conditional depth is lower:
   `L3|L2=0.7463` vs v41 `0.7699`, full hits `2493` vs v41 `2630`; v57 Stage3
   `R@10=0.100638` vs v41 `0.106168`. Thus preserving v41 geometry/statistics alone does not
   preserve Stage3 ranking.
4. v54 remains the best hyperbolic readout variant: its shared-head residual supervision yields
   the highest L1/L2/L3 hits (`22887/5935/3406`) at `R@10=0.105482` (second-best overall), with
   clean Stage2 quantization (`quant_error=0.094341`, `effective_rank=7.139`).

## Independent validation reference hierarchy (enrichment@10, nested lift@10)

| arm | L1 groups / enrichment | L2 enrichment | L3 enrichment | L1->L2 lift | L2->L3 lift |
|---|---:|---:|---:|---:|---:|
| v41 | 138 / 7.149 | 16.466 | 18.280 | 2.303 | 1.110 |
| v54 | 55 / 4.453 | 13.802 | **26.401** | **3.099** | **1.913** |
| v57 | 132 / 7.147 | 15.742 | 19.008 | 2.203 | 1.207 |

v54 trades L1 semantic granularity for stronger nested L2->L3 enrichment and higher L1/L2/L3 Stage3
hits; v57 restores v41-like L1/L2 enrichment but loses Stage3 conditional depth.

## Stage4 MCP comparison (v57 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v57_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`.
- validation paired top10: `1485` vs `806`, delta `+2.745pp`, McNemar `p=2.019e-121`, bootstrap 95% CI
  `[2.503, 2.964]pp`, discordant `806/127`.
- SID: L1 distinct `132` vs `46`, L1 collision `0.986696` vs `0.995364`, L2 collision `0.354566`
  vs `0.569039`, L3 collision `0.036081` vs `0.044346`; migration L1 same_fraction `0.001915`,
  L2/L3 `0`; target overlap@10 `0.4694`, effective rank `24.60` vs `25.31`.

## Consequence for next mechanism (v59)

Since v57 head-detach is nearly inert, v59 should give the residual hyperbolic readout its own
adaptive linear head while keeping v41's full-readout head `W` untouched: `p_full = W q + b`
(v41 Huber primary), `p_res = W_res q_rest` (separate trainable `W_res`, initialized from the
initial `W` shape deterministically, no bias), unit-shell c=1 Lorentz residual loss against
`t_res = t - detach(head(q1))`. Primary Huber trains only `W,b` and all quantization levels;
residual unit-shell loss trains only `W_res` and residual levels `q2/q3/encoder residual path`
(full stop-gradient separation from `W,b,q1`). This preserves v41 head spectrum/L1 while restoring
a live residual readout direction for v54-style angular and nested-refinement gains.
