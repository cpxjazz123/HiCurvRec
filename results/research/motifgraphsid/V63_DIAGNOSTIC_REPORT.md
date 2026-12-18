# MotifGraphSID v63 Diagnostic Report - Quantization Quality vs Residual Hyperbolic Geometry

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v54/v60/v62
  RQ-VAE/head checkpoints, exported Stage2 SIDs/metrics, Stage3 result JSONs, and
  `results/stage0_build_parquet_2018/valid.parquet` (`sha256=c6d90d58...`, 24,772 rows,
  156,609 transitions, 9,913 supported items, 9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V63_DIAGNOSTIC_QUANTIZATION_GEOMETRY.json`
  (`sha256=881f8d445abe52979b2dbeedec2a8523820d632ea80636c76508a5d83fab795c`).

## Readout geometry and quantization (valid target rows)

| metric | v41 (Huber only) | v54 (residual) | v60 (orth residual) | v62 (level-balanced) |
|---|---:|---:|---:|---:|
| full Huber | 0.008457 | 0.009918 | 0.010015 | 0.014958 |
| cos(p_full,t) | **0.6639** | 0.5943 | 0.5894 | 0.5166 |
| cos(p1,t) | **0.5766** | 0.4889 | 0.4828 | 0.4819 |
| cos(p_res,t_res) | 0.3863 | 0.4436 | **0.4507** | 0.2502 |
| orthogonalized residual cosine | 0.3794 | 0.4275 | **0.4308** | 0.2701 |
| residual unit Lorentz | 1.2093 | 1.1490 | **1.1427** | 1.3242 |
| head effective rank | **16.509** | 21.041 | 20.530 | 22.501 |
| head bias norm | **0.1513** | 0.1894 | 0.1845 | 0.1427 |
| residual prediction norm | 0.2575 | 0.1469 | 0.1495 | **0.6187** |
| target residual projection on p1 | **0.1357** | 0.1712 | 0.1852 | **0.3118** |
| L1 distinct / L2 prefixes / L3 triples | 138 / 6568 / 9590 | 55 / 3536 / 9263 | 49 / 3205 / 9191 | 52 / 5082 / 9567 |
| `quant_error` | 0.095603 | **0.094341** | 0.095465 | **0.607342** |
| `effective_rank` (quantizer) | 13.336 (warning) | **7.139** (clean) | **5.799** (clean) | **13.945 (warning)** |
| sid_quality warnings | effective rank | none | none | quant error + effective rank |

Reference hierarchy enrichment@10 (L1/L2/L3) and nested lifts:

| arm | L1 enrichment / lift1->2 | L2 enrichment | L3 enrichment / lift2->3 |
|---|---:|---:|---:|
| v41 | 7.149 / 2.303 | 16.466 | 18.280 / 1.110 |
| v54 | 4.453 / 3.099 | 13.802 | **26.401 / 1.913** |
| v60 | 4.126 / 3.069 | 12.665 | 16.193 / 1.278 |
| v62 | 4.816 / 3.310 | 15.942 | 25.086 / 1.574 |

Stage3 layer hits and R@10:

| arm | L1 | L2 | L3 | full | L2\|L1 | L3\|L2 | R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v41 | 16048 | 4351 | 3350 | **2630** | 0.2711 | **0.7699** | **0.106168** |
| v54 | 22887 | 5935 | 3406 | 2613 | 0.2593 | 0.5739 | 0.105482 |
| v60 | **23128** | **6087** | **3422** | 2572 | 0.2632 | 0.5622 | 0.103827 |
| v62 | 20687 | 4229 | 3194 | 2493 | **0.2044** | 0.7553 | 0.100638 |

Findings:

1. **Clean quantizers are v54 and v60 only** (`quant_error 0.0943/0.0955`,
   effective rank `7.14/5.80`, no warnings). v54 achieves the best residual-centered balance
   (`R@10 0.105482`, L1/L2/L3 hits `22887/5935/3406`, L3 enrichment `26.401`, nested lifts
   `3.099/1.913`); v60 orthogonalization pushes residual cosine/unit Lorentz slightly better
   (`0.4507/1.1427`) and R@5 `0.084450` higher, but coarsens L1/L2 (`49/3205`) and loses
   L2->L3 nested lift (`1.278`) and full hits (`2572`).
2. v41 has the best full/L1 directional alignment (`cos_full 0.6639`, `cos_p1 0.5766`) and
   strongest conditional depth (`L3|L2 0.7699`, full hits `2630`, R@10 `0.106168`) but its
   quantizer has an effective-rank warning (`13.336`).
3. **v62's live level-1 unit-shell term collapses residual/quantization geometry**: full Huber
   doubles to `0.014958`, residual cosine drops to `0.2502`, residual prediction norm jumps
   `0.1495 -> 0.6187`, target residual p1 projection jumps to `0.3118`, quantizer effective rank
   rises to `13.945` and `quant_error` explodes to `0.607342` with both warnings; Stage3
   L2|L1 drops to `0.2044` and R@10 to `0.100638`. This confirms live level-1/full unit-shell
   gradients through shared head/q1 are destructive (like v55 `.415/16.17`).
4. v54 and v60 cleanly bracket the useful residual-supervision tradeoff: raw residual gives R@10/full
   hits and nested L3, orthogonalized residual gives R@5/clean quant; combining their residual
   distances symmetrically (no level-1 live term) is the next testable axis.

## Stage4 MCP comparison (v62 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v62_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`.
- validation paired top10: `1485` vs `806`, delta `+2.745pp`, McNemar `p=2.019e-121`, 95% CI
  `[2.503, 2.964]pp`, discordant `806/127`.
- SID: L1 `52` vs `46`, L1 collision `0.994759` vs `0.995364`, L2 `0.487805` vs `0.569039`,
  L3 `0.035779` vs `0.044346`; migration L1 `0.022072`, L2 `0.000101`, L3 `0`; target overlap@10
  `0.4694`, effective rank `24.60` vs `25.31`.

## Consequence for next mechanism (v64)

v62 proves the level-1 live term is harmful. v54 and v60 both keep clean quantization:
v54 raw residual unit-shell gives best R@10 (`.105482`) and L1/L2/L3 hits/nested L3; v60
orthogonalized residual gives best residual cosine/unit Lorentz and R@5 (`.084450`). v64 will
test a **subspace-balanced shared-head residual unit-shell loss** with no level-1 live term and no
new tunable weight:

\[
L_{\mathrm{unit}}^{\mathrm{sub}}
= \frac{w}{2}\left(d_{\mathrm{raw}}+d_{\perp}\right),\quad w=0.05,
\]
\[
d_{\mathrm{raw}}=\operatorname{mean}_{\mathcal V} d_{\mathbb H,c=1}
(\operatorname{normalize}(Wq_{\mathrm{rest}}),
\operatorname{normalize}(t-\operatorname{detach}(\operatorname{head}(q_1)))),
\]
\[
d_{\perp}=\operatorname{mean}_{\mathcal V} d_{\mathbb H,c=1}
(\operatorname{normalize}(P_\perp Wq_{\mathrm{rest}}),
\operatorname{normalize}(P_\perp(t-\operatorname{detach}(\operatorname{head}(q_1))))),
\]
with \(P_\perp v=v-(v\cdot u_1)u_1\), \(u_1=\operatorname{normalize}(\operatorname{detach}(\operatorname{head}(q_1)))\);
primary v41 Huber full-readout loss remains unchanged and `p1` is detached in both residual terms.
This symmetric average uses the fixed 0.5 factor for the two residual views (no tuning) and avoids
the destructive live level-1 gradient.
