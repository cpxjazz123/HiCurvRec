# Issue #674 — LETTER 协同与多样性正则自首个训练更新启用

固定 ARM:`stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/`。修复前 `main@d8c9eef188f`(机制回归基线 #656 `cb35e1ea2`),修复提交 `f03d24c`(trainer + letter2),测试提交 `d474e19`;配置 SHA-256 `00ed04f4b50e…` 不变。

## 偏差

- 作者 `trainer.py::_train_epoch` 从第一个 epoch 起在真实训练批次调用 `RqVae.compute_loss`,协同项与多样性项以固定系数参与。
- 旧候选 `behavior_weight(epoch)` 在前 500 个 epoch 返回 0;`LetterAux.step` 在 `weight<=0` 时直接返回。首个训练更新因此既无两项正则的损失值,也无其梯度。

## 修复

- `train_rqvae.py`:删除 `BEHAVIOR_WEIGHT_MAX=0.2`/`RAMP_START_EPOCH=500`/`behavior_weight(epoch)`;改为常量 `LETTER_AUX_WEIGHT=0.2` 与 `letter_aux_weight(epoch)`,每个 epoch 返回同一非零预算。
- `letter2.py`:删除 `weight<=0` 的提前返回;`epoch` 仅用于逐 epoch 刷新聚类标签。
- 其余不变:`COEFF_COLLAB=0.10`、`COEFF_DIV=0.01`、梯度预算缩放、批次流程、损失、碰撞守卫和公共训练协议均未改。

## 修复前后对照

修复前源码由 `git archive d8c9eef` 取出,在同一固定批次、码本、标签与采样下运行其真实入口:

| 项 | 修复前(d8c9eef) | 修复后(f03d24c) |
|---|---|---|
| 第 1 epoch 预算 | 0.0 | 0.2 |
| 第 500 epoch 预算 | 0.0 | 0.2 |
| 第 1000 epoch 预算 | 0.2 | 0.2 |
| 首个更新 collab 值 | 0.0(未计算) | 4.3741 |
| 首个更新 div 值 | 0.0(未计算) | 8.1587 |
| 首个更新 encoder 梯度增量 | 0.0 | 2.438e-02(两项合计) |
| 首个更新 codebook 梯度增量 | 0.0 | 2.451e-02(两项合计) |

单项隔离(同一首个更新,置另一项系数为 0):

| 项 | encoder 梯度增量 | codebook 梯度增量 |
|---|---|---|
| 协同项 Eq.(3) | 5.049e-02 | 0.0(STE 路径) |
| 多样性项 Eq.(4) | 0.0(仅码本) | 2.799e-02 |

## 回归

- #656 六项行为全部通过:容量约束聚类标签、Eq.(4) 值、多样性仅码本梯度、Eq.(3) 原始内积、批内 CF 行、真实路径 encoder/codebook 更新。
- 硬选码:`layer._indices(distances, False)` 与 `argmin` 完全一致;`rq.state_dict` 保存/重载后同一 latent 的 token 矩阵完全一致。
- LETTER5 测试 10/10 通过(含 3 个新增时序/梯度测试)。
- 配置未变;按 issue 限制,未运行完整 Stage2 或 Stage3。

## 产物

- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/d474e19875af__00ed04f4b50e__issue674.json`(12 behaviours,ALIGNED;含前后源码 SHA-256)。
- 对照表:`results/research/issue674/letter_timing.md`。
- 检查器:`results/research/issue674/alignment_check.py`。
