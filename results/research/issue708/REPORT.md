# Issue #708 - DRQ 按式 (2) 计算逐商品重建平方范数

## 结论

`ALIGNED`。修复前真实连续入口用 `F.mse_loss(reconstructed, batch)`，在商品维之外又对 d 个表示坐标取平均；论文 Eq. (2) 是逐商品 `||x − D(E(x))||₂²` 对商品取平均。修复只改坐标归约：新增 `continuous_reconstruction_loss`，先对每个商品的 d 个平方差求和，再对 batch 取平均；真实训练循环调用该 helper，`torch.nn.functional` 不再被导入。

## 修复前后证据

| 行为 | 修复前 | 修复后 |
|---|---|---|
| 3 维反例（误差 `[1,2,2]`、`[0,0,0]`） | 1.5 | **4.5** |
| 逐商品直接梯度 | `1/d` | 与参考误差 **0** |
| 真实连续路径损失 | 0.9270 | **7.4158**（参考同值） |
| encoder / decoder 梯度 | 被 `1/d` 缩小 | 4.471249 / 10.924077，均非零 |
| RQ 梯度泄漏 | — | **False** |
| 等大小 2+2 分块 vs 单批 | — | 最大参数梯度差 **1.19e−7** |
| #707 终点保存/重载回归 | — | **1 passed** |
| DRQ 全量测试 | 4/4 | **8/8** |

`old_gradient*7` 与参考梯度误差 2.22e−16，直接证明旧实现只差 `1/d` 缩放。反例与梯度测试使用 float64；真实模型、连续前向与分块测试使用候选 RQVAE。

## 实现与边界

- 候选提交：修复前 `c8bc2dd6adb9`；修复 `87bbfc1b7d87` + 补全调用点 `9128a086903b`。
- 源码 digest：`26153e941d770667a51dcb64560ef114f5d0dfe9430bd1e6cce5bd8be04bb58a`。
- 变更仅 `train_rqvae.py` 与新增 `tests/test_continuous_l2.py`；λ=0、数据、优化器、模型、三码宽度、seed 均未改动。
- 单块与等大小分块由测试覆盖；跨块不等长权重按 Issue 要求另行核查，本轮未改。
- #707 终点逻辑保持不变；其 binding 测试在当前源码上通过。
- **未启动完整 Stage2 或完整 Stage3**（Issue 明确禁止）。

证据：`results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/9128a086903b__noconfig__issue708.json`。审计 `audit_ten.py` 为 ALIGNED (10/10)。
