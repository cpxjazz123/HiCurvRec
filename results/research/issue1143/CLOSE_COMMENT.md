## 结论:PREFIX_CHANNEL_CLOSED

| gate | observed | pass |
|---|---:|---|
| `reassigned in [0.03,0.10]` | 0.146199 | **no** |
| `advantage >= 0.02` | -0.011084 | **no** |
| `p < 0.05` | 0.726062 | **no** |
| `degree_jaccard <= 0.80` | 1.000000 | **no** |

- M1 已消除:严格单趟 pair-swap,每个 item 至多移动一次,无 ICM/多趟/capacity;`passes=1`。
- M2 已消除:fit 1,026 / eval 1,026 的 disjoint first-occurrence split;KMeans 仅在 fit encoder latents 上拟合;Phase 1 L1 桶不参与质心构造。
- 观测 cut `946.880647 -> 953.715148`(reduction `-0.007218`);改派 `150/1,026=0.146199`;`eta=0.023657`。
- 控制 global/degree max cut `0.003867` / `-0.003557`;advantage `-0.011084`;pooled `p=0.726062`;moved Jaccard 均 `1.0`。
- 按 Issue 三分支规则关闭 Forman/L1 前缀通道;不重跑、不调 `eta`/clip/split/阈值。
- 全树 **71 passed**;pairswap **7 passed**;未运行 Stage2/SID/Stage3/Stage4/R2/training。
