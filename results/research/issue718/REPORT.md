# Issue #718 - R3-VAE 用式 (5)–(6) 的评分残差初始化后续码本

## 结论

`ALIGNED`。`R3RQLayer.init_codebook` 原来在每层 KMeans 后减去硬 argmax 质心；真实训练/导出前向减的是式 (5) 的 Top-K 原权重混合。后续层因此看到不同残差。修复改为 `residual = residual - mix_topk(weights, centers)`，与 `forward` 完全同一公式；KMeans 设置、首层投影输入、码本宽度和配置不变。

## 反例与初始化对照

五个三维码字输入同时作为首层 KMeans 质心，参考向量 `(0,0,1)`，K=4：

| 项 | 旧 | 新 |
|---|---|---|
| 首层 KMeans 输入 | 投影残差 | 投影残差（不变） |
| 第二层 KMeans 输入 | 硬减质心后全 `0` | **等于独立 Top-K 混合残差** |
| 第二/三层输入误差 | — | **0 / 0** |
| 三层最终残差误差 | — | **0** |

独立参考只计算归一化点积、全分母 softmax、Top-K 原权重和 `e_{l+1}=e_l−Σw_k c_k`，不调用候选混合/残差函数。测试通过 spy 记录真实 `RQVAE.init_codebook` 路径传给 `KMeans.fit` 的张量。

## 回归

- 真实三层 `RQVAE.forward`/`get_indices` 累计向量与独立递推误差 **0**，硬 SID 逐位相等。
- 保存/重载 SID 精确一致；#717 的 Top-K 前向、梯度、落选行分母梯度继续保持。
- R3 全量 **13/13**。
- 隔离 diff 仅 `model/layers.py` 与新增 `tests/test_r3_init_topk.py`；KMeans 初始化设置、SC/PD 损失接法未改。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `a3734ebbebcf`，源码 digest `b3f30d0d3e13c382d86088f513c4700f336df2178bcc086ac701467117eda716`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/a3734ebbebcf__noconfig__issue718.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
