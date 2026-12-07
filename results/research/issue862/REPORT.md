# Issue #862 — DRQ (base DRQ-VAE) v2 重对齐(per-batch,Var(Z) 诊断与量级审计)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq` |
| 论文 | `arXiv:2606.01844v1` · `reprodce_data/md/06_DRQ.md`(无官方仓库) |
| 候选提交 | `38a04b05b4a6f29e3d949d4f875011109e9f64eb` |
| source digest | `04980ed0bc7952c63b7735aa90004b9713bdca35a42ca5753a9d6dfbcad825df` |
| 配置 SHA-256 | 无 `config/train_config.json`(常量在源码) |
| 证据(paper path) | `.../TIGER_2018_drqk_rq/alignment/38a04b05b4a6__noconfig__issue862.json` |
| 测试 | **25 passed** |

## 论文设置核对

| 项 | 论文 | 本树 |
|---|---|---|
| Stage 1 目标 | 连续 `L = E||x-D(E(x))||² + λL_contrastive` | 相同;`λ=0` |
| RQ/STE | Stage 1 不入图,Stage 2 后验 K-Means | 相同 |
| 码本 | K=**4096**,L=3 | K=**256**(冻结 SID 契约),L=3 |
| 通用训练超参(batch/lr/optimizer/wd/warmup/clip/refit epoch) | **未披露** | batch 4096、lr 1e-3、AdamW、wd 1e-4、warmup 50、clip 1.0、1000-epoch 终点 refit |
| `σ²` | **1.0 × Var(Z)** | 相同 |

`K=4096→256` 与未披露超参保留框架值,均写入 `information_loss`。更新改为 **per-batch**:3 步/epoch,scheduler horizon `SCHEDULE_EPOCHS=1000 × 3 = 3000` 步。

## 1-epoch 量级审计(真实入口,3 步)

| 项 | 值 |
|---|---|
| reconstruction | **0.386492** |
| grad_norm_share(encoder+decoder) | reconstruction **1.0** |
| RQ 参数 | **零梯度、零更新** |
| pre-refit collision | **0.036283**(9,562/9,922) |
| post-refit collision | **0.038097**(9,544/9,922) |
| post-refit active / `K_eff` | 256/256/256;24.871 / 5.749 / 3.019 |
| `σ²` | 5.22996e-5(`1.0×Var(Z)`) |

## 100-epoch 短程哨兵(Stage1 + 终点 refit)

| 项 | 值 |
|---|---|
| pre-refit collision | **0.977122**(227/9,922) |
| **post-refit collision** | **0.081435**(9,114/9,922) |
| active codes | **256 / 256 / 256** |
| perplexity | 175.193 / 171.863 / 174.892 |
| `O_π` | 0.032816 / 0.313345 / 0.526662 |
| `K_eff` | **30.473 / 3.191 / 1.899** |
| `σ²` | 0.00223066(`1.0×Var(Z)`) |
| checkpoint 重载 | `differing_items=0` |
| 终态 loss / lr | 0.066598 / 9.47e-4 |
| 墙钟 | 12.9 s |

Stage 1 连续编码器自身的最近码分配高度集中(pre-refit collision 0.977),但冻结编码器后的 residual K-Means 把三码碰撞降到 **0.0814**,使用 256/256/256 全部码字,`K_eff` 均 >1.1,无退化 warning。

## 判定

- 独立参考:连续重建误差 **0**、RQ 零梯度、refit 与独立 K-Means 误差 **0**、O_π 误差 1.97e-9、K_eff 误差 1.46e-8、`σ²` 匹配 0、per-batch 3/3、参数全 0。
- v2 证据(paper path,9/9)→ `audit_ten.py` DRQ **ALIGNED**,全仓 **21/21 ALIGNED**。
- 未启动正式 1000-epoch Stage2/Stage3;未调参、未重跑、未换种子。
