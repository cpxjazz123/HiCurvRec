# Issue #854 — HG-Rec v2 重对齐(论文参数、per-batch 更新与量级审计)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq` |
| 论文 | `ICML'26 PMLR v306 zhang26ht` · `reprodce_data/md/04_HG-Rec.md` |
| 配置 SHA-256(新) | `ccf6e4c5f203…` |
| 证据(paper path) | `.../TIGER_2018_hgrec3_rq/alignment/fee9ff0a60a9__ccf6e4c5f203__issue854.json` |
| 测试 | **33 passed** |

## 论文超参核对(Table 6, Instruments)

| 项 | 论文 | 本树 |
|---|---|---|
| epoch | 1000 | 1000 |
| learning rate | **0.001** | **0.001** |
| weight decay | **0** | **0** |
| optimizer | **AdamW** | **AdamW** |
| beta | **0.5**(Instruments;Beauty 1.0 / Yelp 0.25) | **0.5** |
| curvature c | **1.0** | **1.0** |
| codebook size | **[64,128,256]** | **[64,128,256]** |
| codebook dim / hidden | 32 / [512,256,128,64] | 32 / [512,256,128] |
| batch / scheduler / clip | **未披露** | 4096 / 50-epoch warmup + linear(per-batch)/1.0 |

`batch`、`scheduler`、`gradient_clip` 与 step 频率论文未披露;保留框架值并逐项记录。单卡分支 batch 4096,3 步/epoch。输入 768-d Sentence-T5,1/n STE 增益与固定 radial scale 作为 #436/#544 数值适配写入 `information_loss`。

## 1-epoch 量级审计(真实入口,3 步)

| 项 | 值 |
|---|---|
| losses | reconstruction **1.564583**;quantization **0.0236307**;commitment **0.0052513**;codebook **0.0052513** |
| 梯度占比(encoder.rq.decoder) | reconstruction **1.0004** / commitment **0.007698** / codebook **0.001358** |
| 1-epoch collision | **0.077202**(9,156/9,922 唯一 SID) |
| 逐层占用 | 64 / 128 / 254 |

四项均为论文 Eq. 8 的 primary 项,无辅助正则;commitment/codebook 为 Q+βC 的分解,β=0.5。

## 100-epoch 短程哨兵(生产 schedule)

| 项 | 值 |
|---|---|
| collision | **0.123665**(8,695/9,922 唯一 SID) |
| active codes | **63 / 123 / 256** |
| perplexity | 51.53 / 94.61 / 247.59 |
| `O_π`(Poincaré) | 0.02293 / 0.01261 / 0.004257 |
| `K_eff` | **43.615 / 79.286 / 234.917** |
| checkpoint 重载 | `differing_items=0` |
| 终态 loss / recon / quant | 0.57111 / 0.51571 / 0.05540 |
| 墙钟 | 19.1 s |

趋势:collision 0.5185(ep5)→0.1087(ep40)→**0.1027(ep45)**→0.1237(ep100);`K_eff` 全程远高于 1.1,无碰撞/塌缩 warning。论文曲线同样在 100–300 epoch 达到最低碰撞后回升。

## 契约与判定

- #436:ball/log 误差 1.19e-7;Poincaré 距离与论文 Eq. 4 误差 **0**;Q+βC 误差 **0**;零点/重合距离 4e-30 且梯度有限(0);checkpoint 重载 0 差异。
- 独立参考:参数 8 项误差 0;per-batch optimizer/scheduler 3/3;真实入口 3 步/epoch。
- v2 证据(`paper` 路径,9/9 behaviors)→ `audit_ten.py` HG-Rec **ALIGNED**,全仓 **21/21 ALIGNED**。
- 未启动正式 1000-epoch Stage2/Stage3;未调参、未重跑、未换种子。
