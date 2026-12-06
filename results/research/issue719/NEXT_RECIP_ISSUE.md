## 背景

`#719` 三次校准冻结欧氏 recip 基线：**2,104 / 2,227 / 2,372**（span 268），
重定 `baseline_ref(recip)=2,372`、`S(recip)=2,402`。#716 的全局曲率 v2 为
**2,115 < 2,402**，且 `c` 从 -0.1 跨到 +0.0865：全局单标量曲率没有保留
recip 的双曲/球面竞争。

本 Issue 是 `#719` 要求的**下一个 recip 专家机制**，不是 v2 的调参或重跑。

## 机制（RecipDualGeometryRQ）

从冻结欧氏 recip 基线
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` 复制新候选树
`TIGER_2018_recipdualgeom_rq`，target/VQ/行为监督保持不变，只替换几何回归头：

- 两个固定曲率专家：双曲 `c_- = -0.1`、球面 `c_+ = +0.1`；
- 对每个商品，门控 `g_i = sigmoid(MLP(q_i))` 从量化向量 `q_i` 预测；
- 损失：

  `L_i = g_i * Huber( d_{c_-}(head(q_i), target_i)^2 )
        + (1-g_i) * Huber( d_{c_+}(head(q_i), target_i)^2 )`

  两个专家共享同一个 `head`，只共享/切换曲率；`g_i` 与 `head` 同时训练。
- 不引入全局 `c`；不引入 test 行为；不做行为正负配对；target 不修改。

**针对的根因**：#716 只有一个全局 `c`，会整体漂移到正曲率而丢失稀疏 recip
可能需要的双曲项。双专家门控让每个商品在两种几何之间做可微选择，且门控来自
可推理时得到的量化向量。

**可证伪预测**：

- 门控应有非退化分布（不是所有商品同一边）；
- 两专家损失均应被优化，单专家端点在代码测试中可复现；
- 若 Stage3 ≥ 2,402 → recip 专家通过；若 < 2,402 → 记录负结果并继续下一个
  recip 机制。

## 启动与边界

- 新树从冻结 `graphcoord/TIGER_2018_graphrecip_rq` 复制，不修改基线；
- 四卡、1000 epochs、seed 42、KMeans `random_state=42`；Stage3 150 epochs、
  beam 20、seed 42；Stage4 PASS + R2 六件套；
- 一次正式运行，不调参、不多 seed、不做消融；
- 不把图曲率塞进 `c`，不使用 test 指标选超参。

## 必测

1. `d_c^2` 在 `c=±0.1` 的球面/双曲公式、有限性、`c=0` 欧氏对照；
2. 门控 `g=0/1` 时损失分别等于对应单专家损失（逐位或极紧容差）；
3. 门控对 head 的梯度非零；两个专家都收到非零梯度；
4. 5 个以上变异检出；真实 `world_size=4` DDP smoke；真实入口 1 epoch。

## 判定与产物

- SID 指标（collision、`l1_hard_er`、entropy、occupancy）在 Stage3 前记录；
- Stage3 同 run trace、Stage4 审计、R2 归档；
- 报告相对 2,132 / 2,402 / #716 2,115 / #710 2,105 / base_rq 2,093 的配对差与
  行级互换，并单独报告门控分布（双曲占比、球面占比）与两专家损失。
- 验收公式：`baseline_ref(recip)=2,372`，`S(recip)=2,402`。
