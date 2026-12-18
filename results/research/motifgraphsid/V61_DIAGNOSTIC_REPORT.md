# MotifGraphSID v61 Diagnostic Report - Orthogonalized Shared-Head Residual Geometry

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v54/v60
  RQ-VAE/head checkpoints, exported Stage2 SIDs/metrics, Stage3 result JSONs, and
  `results/stage0_build_parquet_2018/valid.parquet` (`sha256=c6d90d58...`, 24,772 rows,
  156,609 transitions, 9,913 supported items, 9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V61_DIAGNOSTIC_ORTHOGONALIZED_GEOMETRY.json`
  (`sha256=b41948d5143a81bfa175af4a846ef9b61f4d9429eb1f577020ffac4d073dcfdf`).

## Geometry/head comparison (valid target rows)

| metric | v41 (Huber only) | v54 (shared residual) | v60 (orthogonalized residual) |
|---|---:|---:|---:|
| full Huber | 0.008457 | 0.009918 | 0.010015 |
| cos(p_full,t) | 0.6639 | 0.5943 | 0.5894 |
| cos(p1,t) | **0.5766** | 0.4889 | 0.4828 |
| cos(p_res,t_res) | 0.3863 | 0.4436 | **0.4507** |
| cos(p_res_perp,t_res_perp) | 0.3794 | 0.4275 | **0.4308** |
| residual unit Lorentz distance | 1.2093 | 1.1490 | **1.1427** |
| orthogonalized residual unit Lorentz | 1.2150 | 1.1642 | **1.1615** |
| head effective rank | **16.509** | 21.041 | 20.530 |
| head bias norm | **0.1513** | 0.1894 | 0.1845 |
| level-1 prediction norm mean | 0.5557 | 0.4682 | 0.4624 |
| residual prediction norm mean | 0.2575 | 0.1469 | 0.1495 |
| q1 norm mean | 0.2525 | 0.4356 | **0.4769** |
| residual target projection fraction on p1 | 0.1357 | 0.1712 | 0.1852 |
| pred residual projection fraction on p1 | 0.2066 | 0.2137 | 0.2247 |
| k=10 `cos(p_res, neighbor mean t_res)` | 0.2642 | 0.3800 | **0.3884** |
| L1 distinct / L2 prefixes / L3 triples | 138 / 6568 / 9590 | 55 / 3536 / 9263 | 49 / 3205 / 9191 |

Findings:

1. v60 orthogonalization slightly improves the residual angular geometry over v54: residual cosine
   `0.4436 -> 0.4507`, residual unit Lorentz `1.1490 -> 1.1427`, neighbor residual consistency
   `0.3800 -> 0.3884`; these are the best residual-angular values among v41/v54/v60.
2. But v60 also worsens the shared-head drift: `cos(p1,t)` falls `0.4889 -> 0.4828`, q1 norm rises
   `0.4356 -> 0.4769`, target residual projection onto p1 rises `0.1712 -> 0.1852`, and L1 coarsens
   further `55 -> 49` groups (max bucket `834 -> 991`), L2 prefixes `3536 -> 3205`, L3 triples
   `9263 -> 9191`; L2/L3 collisions rise `0.6436/0.0664 -> 0.6770/0.0737`.
3. The independent validation reference confirms the coarse-L1 tradeoff:

| arm | L1 groups / enrichment@10 | L2 enrichment | L3 enrichment | L1->L2 lift | L2->L3 lift |
|---|---:|---:|---:|---:|---:|
| v41 | 138 / 7.149 | 16.466 | 18.280 | 2.303 | 1.110 |
| v54 | 55 / 4.453 | 13.802 | 26.401 | 3.099 | 1.913 |
| v60 | 49 / 4.126 | 12.665 | 16.193 | 3.069 | 1.279 |

v60 preserves L1->L2 lift near v54 (`3.069 vs 3.099`) but loses L2/L3 enrichment and drops
L2->L3 lift (`1.913 -> 1.279`). Stage3 reflects this: v60 has highest L1/L2/L3 hits
(`23128/6087/3422`) and R@5 `0.084450` above v54/v3/v38, but L3|L2 `0.5622` (v54 `0.5739`,
v41 `0.7699`) and full hits `2572` (v54 `2613`, v41 `2630`) explain its lower R@10 `0.103827`
and NDCG@10 `0.076420`.

## Stage4 MCP comparison (v60 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v60_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`.
- validation paired top10: `1485` vs `806`, delta `+2.745pp`, McNemar `p=2.019e-121`, 95% CI
  `[2.503, 2.964]pp`, discordant `806/127`.
- SID: L1 distinct `49` vs `46`, L1 collision `0.995061` vs `0.995364`, L2 `0.676980` vs
  `0.569039`, L3 `0.073675` vs `0.044346`; migration L1 same_fraction `0.004939`, L2/L3 `0`;
  target overlap@10 `0.4694`, effective rank `24.60` vs `25.31`.

## Consequence for next mechanism (v62)

All residual-only variants either leave geometry near v41 (v57), diverge a separate head (v59), or
coarsen L1 and reduce conditional depth (v54/v60), while v61 shows the L1/depth loss tracks the drop
in `cos(p1,t)` and head-spectrum drift. v62 should test a **level-balanced shared-head hyperbolic
readout**: keep v41 Huber full-readout primary unchanged and use the fixed total auxiliary weight
`w=0.05` as an equal average of two unit-shell c=1 Lorentz terms, one on the level-1 readout
`p1=head(q1)` against frozen unit target `t` (to anchor L1 direction/granularity) and one on the
shared-head residual levels 2+3 `W(q2+q3)` against `t-detach(p1)` (to retain v54 residual angular
gains), without adding tunable weights or a separate residual head.
