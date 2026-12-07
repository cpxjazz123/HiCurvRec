## #834 Part 1 完成（诊断 + K_geo v22，禁训）

### 根因：signed 局部块权重是 v21 −103 的唯一来源

楔形上 v11/v21 的唯一公式差异是局部块权重符号：v11 `|c_k|/Σ|c|`，v21 `c_k/Σ|c|`。
负曲率块 `c_0=-0.31871` 的贡献从 **+0.141842 → −0.141842**。

| 量 | 值 |
|---|---|
| 局部分数 Spearman | **0.5783**（一半边的局部分数重排） |
| kernel Spearman / top-2000 重叠 | 0.9999973 / 1988 |
| kernel 跨 1 翻转 | **0.636%**；平均 |Δ| 0.00287，最大 0.00684 |
| 扩散 top-16 奇异向量 cos | min **0.999743** |
| 目标 10-NN Jaccard（3000 项） | **0.9175** |
| 目标 Procrustes | 0.04347 |
| `l1_hard_er` v11→v21 | 18.7604 → **19.1359** |
| quant_error / effective_rank | 0.12758 → **0.13167** / 11.6456 → **11.5568** |
| L1 occupancy | **245 → 243** |
| L1 first-loss | **12,191 → 12,434（+243）** |
| L2 / L3 first-loss | 7,742 → **7,654** / 1,488 → **1,371** |
| L2\|L1 / L3\|L2 | 0.38463 → 0.37964 / 0.69250 → **0.70730** |
| hits@10 | **2,569 → 2,466（−103）** |

谱与局部邻域几乎不变，损伤来自 RQ 的 **L1 硬簇边界**：+243 个 L1 首失吃掉深层的 −88 L2 / −117 L3 改善。
行级：501 hits 丢失、398 获得；65 个丢失 hits 恰好死在 v21 的 L1。

### K_geo v22（纯流形、零手调）

```
alpha = clip(rho * exp(-(rho-1)^2), 0, 1),  rho = negative_mass / 0.1418421284
w_k   = (1-alpha) c_k/Σ|c| + alpha |c_k|/Σ|c|
```

楔形 `alpha=1` → 精确 v11 无符号局部分数；全正模体 `alpha=0` → 精确 v20 有符号分数；连续、无模体分支/
无查表/无 `K_- * K_+`；零曲率 `K≡1`，显式零对角对称化。

### 离线证据

- v22 目标 sha `59a717cc…`，vs v11 Procrustes **2.24e-10**（raw 最大差 `2.33e-10`，coords `1.19e-7`）。
- vs #579 Procrustes **0.50713**（被禁双核差距未变，符合 #830）。
- 五模体：m3/m4/ffl `alpha=0` 精确（v20 逐位）；recip `alpha=7.649e-8`，kernel 最大 Δ **2.04e-8**。
- 全量测试 **56 passed**；4-rank gloo DDP PASS（finite/nonzero）；红证（强制 signed）被捕获。
- 未启动任何 Stage2/SID/Stage3/Stage4（Part 1 禁训）。

交付：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/`（`model/*.py` 零 diff）与
`results/research/issue834/`（DIAGNOSIS/HYPOTHESES/TARGET_COMPARE/TREE_SHA256SUMS/FROZEN_INPUTS）。
