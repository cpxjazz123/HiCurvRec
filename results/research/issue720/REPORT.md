# Issue #720 - R3-VAE 按完整三层 SID 计算 SC/PD 簇

## 结论

`ALIGNED`。`RQVAE.forward` 已从量化层取得三列硬索引，却把 `tokens[:,0]` 传给 SC/PD，导致首码相同、后层码不同的商品被合并。修复把完整三列 SID `tokens` 传入 `metric_losses`；`semantic_cohesion`/`preference_discrimination` 用完整元组分组，同时保留 1-D 单码兼容路径。SC/PD 核函数、边界处理、系数、输入向量来源和梯度类型未改。

## 反例与修复

四个商品 SID `(3,1,0),(3,1,0),(3,2,0),(3,2,0)`，两个完整簇内量化向量相同，两簇方向正交：

| 项 | 旧（仅首码） | 新（完整 SID） |
|---|---|---|
| SC | **1/3** | **1** |
| PD | **0**（合并为单簇） | **−2** |
| metric = −SC+PD | — | **−3** |

只用第三码分开的 `(3,1,0),(3,1,0),(3,1,1),(3,1,1)` 同样得到 SC=1、PD=−2，说明末层进入键。独立参考按完整元组分组，不调用候选 `semantic_cohesion`/`preference_discrimination`。

## 验收

- 四商品反例与第三码分离：标量与独立参考差 **0**。
- q/p 对 SC/PD 的梯度与独立固定硬簇参考差 **0**；硬 SID 索引不可微，未改梯度类型。
- 真实 `RQVAE.forward` 传入 `[N,3]` tokens，metric 与独立全 SID 参考差 **0**。
- #717 Top-K 前向/梯度与 #718 初始化回归继续通过；R3 全量 **17/17**。
- 隔离 diff 仅 `r3.py`、`model/model.py` 与新增测试；未改 SC/PD 核、系数、重建目标。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `a30ca50253d4`，源码 digest `a7aa309e2813e323a3f08417aae9e10305e9f896af072d22b7dafa58ec98bffc`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/a30ca50253d4__noconfig__issue720.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
