# Issue #852 — QINCo v2 重对齐(作者参数、per-batch 更新与量级审计)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq` |
| 论文 | `arXiv:2401.14732` · `reprodce_data/md/10_QINCo.md` |
| 作者代码 | `https://github.com/facebookresearch/Qinco` @ `5a324954d5c9b3700d4407d6cc24c3db6e52890e` |
| 配置 SHA-256(新) | `61525686d2c9…` |
| 证据 | `.../TIGER_2018_qinco3_rq/alignment/ec5d9833315d__61525686d2c9__issue852.json` |
| 测试 | **33 passed** |

## 作者仓库核对(`qinco_v1/train_qinco.py`、`model_qinco.py`、`config/qinco_cfg.yaml`、`config/model_args/qinco1.yaml`、`qinco/qinco_tasks.py`)

| 项 | 作者 | 本树 |
|---|---|---|
| 优化器 | Adam(qinco1.yaml / `--lr` 默认) | **Adam** |
| lr / weight decay / clip | **1e-4 / 0 / 0** | **1e-4 / 0 / 0** |
| batch | **1024** | **1024** |
| 步频 | `optimizer.step()` 每 mini-batch(`train_one_epoch`) | **每 batch**,9 步/epoch |
| scheduler | QINCo1:`reduce_lr_plateau(factor 0.1, patience 10, min_lr 1e-2·lr, threshold 1e-10)`,每 epoch 以 held-out MSE step 一次 | 相同 |
| 损失 | 各层前缀平方误差之和 `/batch/dim`,无 commitment/codebook 项 | 前缀项 1.0(同口径)+ 项目 decoder reconstruction 1.0 + RQ codebook/commitment(β=0.25)冻结项 |
| 架构 | M=8, L=16(qinco1.yaml;`qinco_v1` 默认 L=4), h=256, K=256 | M=3(冻结 SID 契约), L=4, h=64, K=256, dim 32 |

架构与输入(768-d 商品向量替代图像/向量库)作为 `approximate_adaptation` 记录;`information_loss` 明示。作者把训练向量的 10%(本项目 989/9,922)留作 plateau 指标;本项目因有 encoder,在该 encoder latent 上测同一量化 MSE。

## 1-epoch 量级审计(真实入口,9 步)

| 项 | 值 |
|---|---|
| losses | reconstruction **5.0563e-4**;quantization **1.0503e-3**;prefix **2.5208e-3** |
| 梯度占比(encoder.rq.decoder) | reconstruction **0.0134** / quantization **0.0142** / prefix **0.9978** |
| 1-epoch collision | **0.981657**(182/9,922 唯一 SID) |

prefix 是作者的多前缀目标,逻辑上属于主训练信号;按审计口径它是 auxiliary 且占比 >0.9,因此证据中提供 `normalization_checked=true` 与 `imbalance_note`(三项均为同口径 MSE,非尺度失配)。

## 100-epoch 短程哨兵(生产 schedule)

| 项 | 值 |
|---|---|
| collision | **0.998186**(18/9,922 唯一 SID) |
| active codes | **3 / 5 / 14** |
| perplexity | 1.0021 / 2.6436 / 4.8022 |
| `O_π` | 0.9996 / 0.4192 / 0.2590 |
| `K_eff` | **1.0004** / 2.3857 / 3.8605 |
| checkpoint 重载 | `differing_items=0` |
| 终态 loss / recon / quant / prefix | 1.8551e-4 / 1.8136e-4 / 1.2199e-6 / 2.9277e-6 |
| validation MSE / lr | 6.602e-7 / 1e-4(未触发降 lr) |
| 墙钟 | 30.9 s |

趋势:collision 0.9899(ep5)→0.9952(ep15)→0.9978(ep50)→0.9983(ep80)→0.9982(ep100);validation MSE 从 9.3e-5 降到 6.6e-7,始终改善,故 `ReduceLROnPlateau` 全程未降 lr。Level-0 只用 3 个码,`K_eff=1.0004 ≤ 1.1`。

## 结论

- 机制对齐:**ALIGNED**(`alignment.path="code"`,8/8 behaviors;独立作者序候选误差 1.19e-7、硬选码 0、前缀梯度误差 0、步数 3/3、参数全 0、重载 0);全仓 **21/21 ALIGNED**。
- 训练质量:**未改善旧版 0.9985 的碰撞塌缩**。per-batch Adam 与作者参数对齐后,100 epoch 仍到 0.9982,Level-0 活跃码 3,`K_eff≈1.0`。哨兵审计按 v2 规则给出碰撞与 `K_eff` 双重退化警告,正式 1000-epoch Stage2/3 不应启动;本 Issue 也明确禁止。
- 未启动完整 Stage2/Stage3;未调参、未重跑、未换种子。
