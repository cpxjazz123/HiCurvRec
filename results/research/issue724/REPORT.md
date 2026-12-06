# Issue #724：HG-Rec 整组机制对齐与回归

## 范围

固定树 `stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq`，只做机制检查、最小导出与回归，不启动完整 Stage2/Stage3。

## 已合入与修复

- **PR #723**：已合入 `0afdce69dc11336e8f98a6ed54ff984c5f76522e`，`CODEBOOK_SIZE=[64,128,256]`、`CODEBOOK_DIM=32`。
- **单卡分块权重**：`train_rqvae.py` 原先把每个块的损失除以 `len(loader)`，4096+4096+1700 时尾块商品获得更高权重。新增 `chunk_loss_share(loss, chunk_items, epoch_items)`，按 `chunk_items/epoch_items` 累加；日志也累加加权 share。2+1/1+2 对单批的最大误差 `9.54e-7`，旧规则误差 `0.642/0.327`。

## 机制核对

### 差异化码本

- 三层权重形状 `(64,32)`、`(128,32)`、`(256,32)`；逐层 KMeans 初始化分别使用 64/128/256 个簇。
- 原始三列 SID 范围分别 `<64`、`<128`、`<256`；`_extend_collisions` 从 `64+128+256=448` 起算，重复行的 occurrence 为 `448,449,448`，最终 SID 唯一。
- checkpoint 重载后的 SID 与保存前逐位一致。

### 双曲几何与损失

- `exp0`/`log0` 互逆误差 `5.96e-8`，球内点严格 `<1`；零点有限；近边界点反向有限。
- 选码是 Poincaré 距离的 argmin；残差是切空间 `r_l = r_{l-1} - e_l`（式 (7)），与 Möbius 选码对照通过。
- 重建损失用 `radial_scale=1.0` 的 `_ball(target)`、`_ball(reconstructed)`，与作者 `expmap0 + proj_to_ball` 一致；量化项两端使用同一校准 `radial_scale`，实测误差 0。
- 量化项按论文式 (8) **逐层求和**，权重为 `Q + beta*C`，`BETA=0.25`（论文 Instruments 设置）。

### 论文与作者代码分歧（显式记录）

| 项 | 论文 / 当前口径 | 作者代码 | 处理 |
|---|---|---|---|
| 量化层归约 | 式 (8) 求和；当前求和 | `utils.py:327` 对逐层损失取均值 | 保留论文求和，记录作者均值 |
| 权重顺序 | `Q + beta*C`（codebook 项在前） | `C + beta*Q` | 保留论文顺序，记录作者差异 |
| beta | Instruments 论文 0.25 | 默认 1.0 | 使用 0.25，记录默认差异 |
| STE | 式 (7) 仅定义前向残差；当前 `1/n_layers` 增益 | 每层直接 `x+(q-x).detach()` | 前向误差 `6.05e-9`；当前总梯度均值 `0.703704`，作者 `1.0`。作者直通会在切空间减法后截断深层编码器路径；当前 1/n 保留深层 commitment 到 encoder 的路径（#544），作为框架适配记录 |

## 回归

- HG-Rec 全量 `29 passed`。
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_hgrec3_rq/alignment/<commit>__<config>__issue724.json`；`audit_ten.py` 10/10 ALIGNED。
- 未运行完整 Stage2/Stage3，未调参、未改变 #436 历史记录。
