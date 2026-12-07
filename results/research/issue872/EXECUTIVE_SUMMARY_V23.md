# K_geo v23 — Executive Summary / 执行摘要

Protocol: 2018 Instruments, frozen Stage3 (`n_eval = 24,772`, 150 epochs, beam 20, seed 42).
All numbers below are the Series A–D values in `PLOT_DATA_V23.json`, extracted read-only from
`issue857 MAIN_TABLES.json`, `issue865 OVERHEAD_TABLE.json`, `issue868 REFERENCE_PROVENANCE_V23.json`
and `issue869 BASELINE_COMPARISON_V23.json`.

## 中文要点

- 五模体 `K_geo v23` 平均 **2,372.80** hits@10，最佳 **2,497**（wedge）；`base_rq` **2,093**
  （均值 +279.80，最佳 +404）。
- 相对冻结欧氏基线五个模体全部正增益：**+46 / +66 / +112.67 / +54.67 / +13**。
- 21 个已完结外部复现臂范围 **1,286（GHRQ-VAE）– 2,422（ReSID）**，均值 **1,940.24**；
  无一超过 v23 最佳 2,497。
- 分层条件命中 `L2|L1 = 0.329–0.393`、`L3|L2 = 0.647–0.812`；离线核构建单 CPU
  `kernel 1.043–6.278 s`、`SVD 6.728–60.408 s`。
- 证据链：#868 `60/60` 参照溯源；#869 27 行外部对比（4 passed）；#870 六源表两遍编译
  （4 passed、0 undefined）。

## English

Five-motif mean **2,372.80** hits@10, best **2,497** (wedge) versus `base_rq` 2,093
(mean +279.80, best +404). All five motifs improve over the frozen Euclidean baseline
(+46/+66/+112.67/+54.67/+13). The 21 completed external reproductions span 1,286–2,422
(mean 1,940.24) and none exceeds 2,497.

## Series A — hits@10 (R@10 / NDCG@10 where the named sources record them)

| motif | K_geo v23 | Euclidean baseline | Stage-1 | base_rq | v23 R@10 | v23 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| wedge | 2497 | 2451 | 2611 | 2093 | 0.1008 | 0.0734 |
| m4 | 2372 | 2306 | 2404 | 2093 | 0.0958 | 0.0723 |
| m3 | 2414 | 2301.33 | 2366 | 2093 | 0.0974 | 0.0714 |
| recip | 2289 | 2234.33 | 2282 | 2093 | 0.0924 | 0.0682 |
| ffl | 2292 | 2279 | 2321 | 2093 | 0.0925 | 0.0698 |

## Series B — conditional hits and first-loss rows

| motif | L2\|L1 | L3\|L2 | first L1 | first L2 | first L3 | full |
|---|---:|---:|---:|---:|---:|---:|
| wedge | 0.3717 | 0.7226 | 12474 | 7727 | 1268 | 806 |
| m4 | 0.3553 | 0.7020 | 12419 | 7964 | 1308 | 709 |
| m3 | 0.3450 | 0.7569 | 12292 | 8174 | 1047 | 845 |
| recip | 0.3927 | 0.6474 | 12681 | 7343 | 1674 | 785 |
| ffl | 0.3293 | 0.8122 | 13600 | 7493 | 691 | 696 |

## Series C — offline construction (single CPU) vs hits@10 gain

| motif | kernel s | SVD s | total s | zero-curvature s | Δhits vs baseline |
|---|---:|---:|---:|---:|---:|
| wedge | 6.278 | 13.352 | 19.630 | 12.015 | +46 |
| m4 | 1.043 | 60.408 | 61.451 | 52.481 | +66 |
| m3 | 4.012 | 12.236 | 16.248 | 16.682 | +112.67 |
| recip | 1.310 | 6.728 | 8.039 | 2.636 | +54.67 |
| ffl | 3.998 | 12.436 | 16.433 | 9.943 | +13 |

## Series D — v23 vs base_rq vs 21 completed external reproductions

- `base_rq` 2,093; `K_geo v23` mean 2,372.80, best 2,497.
- External arms (21, sorted): ReSID 2,422, QuaSID 2,383, CoST 2,283, MME-SID 2,188, Guided SID 2,135,
  QINCo 2,070, HypRQ-VAE 2,032, DRQ 2,024, RQ-OPQ 2,014, SimVQ 1,992, GRIT-VQ 1,982, R3-VAE 1,922,
  SDQ-VAE 1,909, HyperVQ 1,849, AdaSID 1,843, DIGER 1,791, Rotation Trick 1,735, LETTER 1,704,
  HG-Rec 1,686, DRQ+CL 1,495, GHRQ-VAE 1,286.
