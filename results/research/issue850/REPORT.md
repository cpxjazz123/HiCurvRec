# Issue #850 — Rotation Trick v2 重对齐(作者仓库参数、per-batch 更新与量级审计)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq` |
| 论文 | `arXiv:2410.06424v2` · `reprodce_data/md/09_RotationTrick.md` |
| 作者代码 | `https://github.com/cfifty/rotation_trick` @ `99104924a2a61d393be30567ee8a47b350050622` |
| 候选提交 | `781c0cf9d9c8960112dcb1775f1a98f2d7095ac4` |
| 配置 SHA-256 | `c3a17a03d7c7082e60430697f9e3c64d54491e24f3209ee64992cc557c2be6ba` |
| 证据 | `.../TIGER_2018_rot2_rq/alignment/781c0cf9d9c8__c3a17a03d7c7__issue850.json` |

## 作者仓库核对(`src/scripts.sh`、`src/train_utils/{utils,schedulers}.py`、`src/models/vq_vae.py`)

| 项 | 作者值 | 本树 |
|---|---|---|
| 优化器 | AdamW, betas (0.9, 0.99) | AdamW, betas (0.9, 0.99) |
| lr / weight decay | 1e-4 / 1e-4 | 1e-4 / 1e-4 |
| 有效 batch | 32 × 8 累积 = **256** | **256** 单步(单卡,无累积拆分) |
| 步频 | 每个 mini-batch `optimizer.step()` + `scheduler.step()` | **每 batch 一步**,39 步/epoch(9,922/256) |
| scheduler | 线性 warmup 3000 步 → cosine 到 lr/2,50000 步 | 相同(以乘法因子实现) |
| β(commitment) | 1.0 | **1.0** |
| 重建口径 | `F.mse_loss` | `F.mse_loss` |
| 码本 | EMA decay 0.8 + cosine lookup,无 codebook loss | 可学习码本 + codebook loss,Euclidean residual lookup(**近似适配,见下**) |

**近似适配(`approximate_adaptation`)**:作者用 256×256 图像与单层 VQ;本树是 768-d 商品向量 + 三层残差 RQ。EMA/cosine 码本会改变 #623–#655 已验证的算子与冻结 SID 契约,故保留可学习码本 + codebook loss 与 Euclidean residual lookup,并在 `information_loss` 中逐项记录。`get_very_efficient_rotation` 的精确 VJP、硬前向与“单一旋转分支”保持不变。

## 1-epoch 量级审计(真实入口,39 步)

| 项 | 值 |
|---|---|
| losses | reconstruction **5.0469e-4**;quantization(codebook + β·commitment)**3.4469e-5** |
| 梯度占比(encoder.rq.decoder) | reconstruction **0.9588** / quantization **0.1837**(辅助/主 0.19 < 10,辅助占比 < 0.9) |
| 1-epoch 碰撞率 | **0.03679** |
| `K_eff`(1 epoch) | 23.51 / 25.73 / 23.56 |

## 100-epoch 动力学哨兵(生产 schedule)

| 项 | 值 |
|---|---|
| 碰撞率 | **0.31949**(raw unique 6752/9922) |
| 逐层活跃码 | **14 / 127 / 254** |
| perplexity | 8.92 / 84.88 / 137.84 |
| `O_π` | 0.14921 / 0.02504 / 0.03524 |
| `K_eff` | **6.702 / 39.936 / 28.373**(单层 Var(Z) 口径) |
| checkpoint 重载 | **differing_items = 0**,raw collision = reported |
| 趋势 | collision 0.333(ep5)→0.360(ep25)→0.247(ep45)→0.235(ep65)→0.244(ep85)→0.319(ep100);Level-1 活跃码从 155 收敛到 14 |

per-batch + 作者参数把 1-epoch 碰撞率压到 0.037;100 epoch 时 Level-1 使用集中(14 码),三码碰撞 0.319,低于 0.40 硬门槛但高于理想;`K_eff` 全部 > 1.1,属于使用集中而非塌缩,正式全链前需诊断。

## 验证与判定

- `pytest tests -q` → **24 passed**(per-batch 步数/调度形状/参数值/诊断;删除已失效的 epoch 累积权重测试)。
- 独立参考:rotation VJP 与作者公式误差 **0**;硬前向=最近码 0;单一旋转分支 0;optimizer/scheduler 步数 3/3;作者参数 8 项误差 0;`K_eff·O_π=1` 误差 0。
- v2 证据(code path,8/8 behaviors)→ `audit_ten.py` **Rotation ALIGNED**,全仓 **21/21 ALIGNED**。
- 未启动 1000-epoch 正式 Stage2 或 Stage3。
