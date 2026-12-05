# Issue #709 - DRQ 保持不等长分块的逐商品梯度权重

## 结论

`ALIGNED`。旧入口把每块已经按块内商品平均的损失再乘 `1/n_chunks` 反传；块越短，块内每个商品的系数越大。修复改为每块乘 `chunk_items / epoch_items`，`epoch_items` 在单卡取完整训练集商品数、DDP 取本 rank 的 sampler 商品数；一次优化更新前的梯度因此等于对全部商品逐商品平方范数求均值。epoch 的 `loss/recon` 同样由加权块损失求和，不再取块均值。

## 反例与修复后

| 行为 | 旧规则 | 新规则 |
|---|---|---|
| 2+1 分块 vs 单批（loss + 全参数梯度） | 误差 **1.455** | **2.98e−8** |
| 1+2 分块 vs 单批 | 误差 **2.423** | **3.58e−7** |
| 等长 2+2 vs 单批 | 2.98e−8 | 2.98e−8 |
| 2+1 每个商品系数 | 1/4、1/4、1/2 | 1/3、1/3、1/3 |
| 冻结 9,892 商品，4096/4096/1700 | 尾块商品系数为满块商品的 **2.4094 倍** | 全部 **1/9892** |

冻结划分来自归档 `stage2_93cab1c4…/TIGER_2018_drqk_rq/result/logs/training_metrics.jsonl` 的 `"train_items": 9892`；实际尾块 1700 个商品。候选真实 encoder/decoder 前向用于全部对照，比较的是单次更新前的裁剪前参数梯度。

## 未改与回归

- 数据、顺序、优化步数、梯度裁剪、调度器、多卡调用契约与连续目标未改；DDP 仍是各 rank 自身均值后由 DDP 平均。
- Eq. (2) 逐商品坐标和保持（loss 误差 0）；RQ 梯度泄漏 false；λ=0 的连续目标未变。
- #707 终点 binding 测试 **1 passed**；DRQ 全量 **12/12**。
- 隔离 diff 仅 `train_rqvae.py` 与新增 `tests/test_continuous_chunk_weighting.py`。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `e38ad98a33c2`，源码 digest `fb4b523dcfcdf9d5bcebfc6770b0e542485ddae25deda09e0a2bcf884d165fe7`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/e38ad98a33c2__noconfig__issue709.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
