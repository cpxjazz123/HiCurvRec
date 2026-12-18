# MotifGraphSID v71 Diagnostic Report - Target and Readout Geometry of v70 vs v41/v38

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen targets v3/v38/v41/v70 (`results/research/motifgraphsid/motifgraphsid_target_v*.npz`),
  saved v38/v41/v54/v68/v70 RQ-VAE checkpoints and `motifgraphsid_head.pth`, Stage2 metrics,
  Stage3 result JSONs, and the independent `results/stage0_build_parquet_2018/valid.parquet`
  reference transitions (24,772 rows; 156,609 transition pairs; 9,913 supported items;
  9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for reference.
- Output: `V71_DIAGNOSTIC_TARGET_READOUT_GEOMETRY.json`
  (`sha256 cf653a879ef57d7f3b36219b69859d292f856fabe87a852cb58aee5d6eca1c97`).

## 1. Target geometry and independent reference hierarchy

| target | effective rank | mean pairwise cos | top10 neighbor cos | ref overlap@10 / enrichment | ref hierarchy enrich@10 | lift 5->10 / 10->20 / 20->50 |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 25.314 | .1148 | .7821 | .0186 / 18.39x | 1.014 | .954 / .986 / 1.000 |
| v38 | 25.917 | .0366 | .7618 | .0185 / 18.31x | 1.017 | .947 / .983 / 1.000 |
| v41 | 24.600 | .0367 | .7749 | .0185 / 18.26x | 1.013 | .954 / .987 / 1.001 |
| v70 | 24.988 | .0361 | .7736 | .0185 / 18.26x | 1.014 | .953 / .986 / 1.000 |

Target neighbor overlaps (unit cosine top-10 / top-50):

| pair | top10 overlap | top50 overlap |
|---|---:|---:|
| v41 vs v70 | **.8491** | **.8805** |
| v38 vs v41 | .7414 | .7882 |
| v38 vs v70 | .7224 | .7724 |
| v3 vs v41 | .4674 | .5363 |
| v3 vs v38 | .5125 | .5772 |
| v3 vs v70 | .4749 | .5432 |

- v70 target reference overlap/enrichment and nested hierarchy lifts are indistinguishable from
  v41/v38 (all ~18.3x at top10, hierarchy enrichment ~1.01, lifts .95/.986/1.00).
- v70 is a small perturbation around v41 (top10 overlap .849), nowhere near the v38-v41
  separation (.741) or v3-v41 (.467). Independent valid reference hierarchy does **not**
  reveal target overfitting or smoothing as the explanation for v70's Stage3 drop.

## 2. Readout / assignment / encoder geometry

| metric | v38 | v41 | v54 | v68 | v70 |
|---|---:|---:|---:|---:|---:|
| own full Huber mean | .0089 | **.0085** | .0099 | .0104 | **.0085** |
| cos(full p, own t) | .6448 | **.6639** | .5943 | .6019 | .6595 |
| cos(p1, own t) | .5533 | **.5766** | .4889 | .4787 | .5716 |
| cos(p_res, t_res) | .3861 | .3863 | .4436 | **.5140** | .3872 |
| residual unit Lorentz distance | 1.2110 | 1.2093 | 1.1490 | **1.0731** | 1.2088 |
| prediction norm mean | .6013 | **.6192** | .4963 | .3950 | .6144 |
| p1 norm mean | .5339 | **.5557** | .4682 | .3189 | .5490 |
| head weight effective rank | 16.72 | 16.51 | 21.04 | 22.31 | 16.54 |
| head bias norm | .1442 | .1513 | .1894 | .0889 | .1592 |
| cross-v41-target cos(full) | .6400 | .6639 | .5943 | .6019 | .6568 |
| L1 used/unused norm ratio | 2.630 | 2.814 | 3.963 | 1.153 | 2.936 |
| L1 used-row mean cos | .3010 | .2945 | .1674 | .1818 | .3015 |
| L1 max bucket / entropy bits | 243 / 6.699 | 342 / 6.627 | 834 / 4.893 | 1365 / 4.345 | 426 / 6.670 |
| encoder centered effrank | 13.96 | 13.34 | 7.14 | 10.10 | 13.47 |
| encoder−quantized L2 mean | .0971 | .0956 | .0943 | .0996 | .0966 |
| H(L3\|L2) bits / L2 singleton fraction | .797 / .737 | .856 / .737 | 2.074 / .514 | 2.976 / .506 | .849 / .737 |
| Stage3 R@10 / L3\|L2 / full hits | .104796 / .7759 / 2596 | **.106168 / .7699 / 2630** | .105482 / .5739 / 2613 | .101041 / .4353 / 2503 | .102656 / .7569 / 2543 |

- v70's readout geometry is almost indistinguishable from v41 (`cos(full) .6595 vs .6639`,
  `cos(p1) .5716 vs .5766`, Huber `.0085`, prediction norm `.6144 vs .6192`, head effrank
  `16.54 vs 16.51`, cross-v41-target cos `.6568`). Its Stage2 L1/L2/L3 occupancy
  (`142/6575/9585`, `H(L3|L2) .849`, singleton `.737`) is likewise v41-like.
- Nevertheless Stage3 drops: R@10 `.102656 vs .106168`, L1 hits `15210 vs 16048`,
  first-loss `9562 vs 8724`, L2 `4261 vs 4351`, L3 `3225 vs 3350`, full `2543 vs 2630`.
  The drop is therefore **not** explained by readout alignment, encoder geometry, codebook
  used/unused norm ordering, or independent reference hierarchy; it is a sensitive Stage3
  effect of subtle target/SID partition shifts (`v41-v70` top10 target overlap .849; SID
  migration L1 .108, L2 .0011).
- v38 and v41 are both geometry-clean pure-Huber-target systems: v38 has best NDCG
  (`NDCG@5 .071521`, `NDCG@10 .078136`) and R@10 `.104796`; v41 has best R@10 `.106168`
  and R@5 `.084733`; their targets differ substantially (top10 overlap .741). This motivates
  a deterministic hyperbolic bridge between the two frozen targets rather than another
  trainable consistency term on top of v41.

## 3. Stage4 MCP refresh (v70 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v70_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/ccc3091f8618_5ac79efa7647/collect.json`
  (`sha256 2392fdbaa9b5aae24a8008529d96fdfcdce86d80ad7eccf237a29d7de78df5a8`).
- validation paired top10: `1481 vs 806`, delta `+2.729pp`, McNemar `p=8.672e-122`,
  95% CI `[2.4905, 2.9677]pp`, discordant `798/123`.
- SID: L1 `142 vs 46` (collision `.985688 vs .995364`, entropy `6.669 vs 5.100`),
  L2 `6575 vs 4276` (`.337331 vs .569039`), L3 `9585 vs 9482` (`.033965 vs .044346`);
  migration L1 `.011691`, L2 `.000101`, L3 `0`.
- target geometry: effective rank `24.988 vs 25.314`, neighbor overlap@10 `.4769`,
  valid mask agreement `1.0`.
- v70 vs v41/v54 (`66404b93...` / `68c99c73...`): validation top10 `1481 vs 1485`
  (-.016pp, p=.7080, CI [-.0809,.0445]); target overlap `.8497`; SID v70 vs v41
  `142/6575/9585` vs `138/6569/9590`; vs v54 `142/6575/9585` vs `55/3536/9263`.

## 4. Next step (v72 specification)

`HYPERBOLIC_MECHANISM_v72.md` specifies a deterministic **Lorentz geodesic-midpoint target**
between the frozen v38 (best NDCG) and v41 (best R@10) targets, with the exact v41 pure-Huber
readout and no trainable target/readout terms. The midpoint is computed on the c=1 Lorentz
hyperboloid (`exp_0`, Minkowski-normalized sum, `log_0`, unit tangent projection), equal
1/2 weights fixed by symmetry, no tuning. Hypothesis: combines v38/v41 target strengths while
preserving v41 readout geometry/deep hierarchy, aiming to exceed v41 R@10 `.106168` with
competitive NDCG.
