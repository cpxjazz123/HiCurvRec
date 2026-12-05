# Issue #711 - DRQ 离线残差最近邻改用直接平方差

## 结论

`ALIGNED`。`drqk.residual_kmeans_refit` 与 `RQVAE.get_indices` 共用 `VQLayer._distances`，旧实现用 float32 范数展开 `||r||² − 2r·c + ||c||²`。反例 `r=(1,0)`、`c0=(1,2^-13)`、`c1=(1,0)`：两项点积均为 1，`||c0||² = 1 + 2^-26` 舍入为 1，旧距离得 `[0,0]` 并错选索引 0；直接逐坐标平方差得 `[2^-26,0]`，选索引 1。修复只把 `_distances` 改为直接逐坐标差平方求和。

## 修复前后

| 检查 | 旧 | 新 |
|---|---|---|
| 反例距离 | `[0, 0]` | **`[2^-26, 0]`** |
| 反例硬索引 | 0 | **1** |
| `RQVAE.get_indices` | 0 | **1** |
| 真实 sklearn 拟合后索引（两个点） | `[0, 0]` | **`[0, 1]`** |
| 第二点第一层残差 | `[0, -2^-13]` | **`[0, 0]`** |
| 交换码字 | — | 索引 **0** |
| 真正等距 | — | 首索引 **0** |
| 64 个普通样本 vs 直接参考 | — | **0/64 不一致** |

真实拟合使用候选 `residual_kmeans_refit` 与 sklearn KMeans；独立参考只按现有码本顺序计算逐坐标平方差、求和和硬 argmin，不调用候选距离函数。

## 回归与边界

- 三层真实拟合、checkpoint 保存与重载、逐层质心/残差/原始三码/完整 SID：`test_drq_checkpoint_binding.py` **1 passed**。
- #707–#709 行为继承：DRQ 全量 **15/15**；式 (2) 坐标和、等长/不等长分块、λ=0、RQ 无连续训练梯度均由既有测试覆盖。
- 保留冻结编码器、K-Means 拟合与顺序、硬 argmin、真正并列首索引、单商品分配与训练配置；无全局精度改动、新容差平局或额外损失。
- 隔离 diff 仅 `model/layers.py` 与新增 `tests/test_offline_nearest_squared.py`。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `db782d186f5f`，源码 digest `66221787e224c505bf4ae634a747013e7a1e4f46b0b47c615324569d3ec5e134`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/db782d186f5f__noconfig__issue711.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
