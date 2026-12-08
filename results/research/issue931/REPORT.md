# Issue #931 — QuaSID v2 原地重对齐（TIGER_2018_quasid2_rq）

## 结论

按 v2 标准原地重对齐 QuaSID：更新步频改为**每个 mini-batch 一次 `optimizer.step()`**，
每个 step 重新采样 QuaSID pair batch 计算 `L_cl` 与 HaMR；优化器对齐论文
**Adam / lr=3e-4 / weight_decay=1e-5**。1-epoch `scale_audit` 与 50-epoch
`dynamics_sentinel` 均已实测，`genrec.alignment/2` 证据判 **ALIGNED**。
按 Issue 约束，**没有启动正式 1000-epoch Stage2 或 Stage3**。

## 机制改动

| 项 | 旧 | 新 |
|---|---|---|
| 更新步频 | 整 epoch 累积重建/量化梯度 + 每 epoch 1 次 pair 反向，epoch 外 1 次 step | 每 mini-batch 1 次 step（3 steps/epoch） |
| pair batch | 每 epoch 采样 1 次（2048） | 每 step 采样 1 次（2048），seed=(epoch, step) |
| 优化器 | AdamW | **Adam** |
| lr | 1e-3 | **3e-4** |
| weight decay | 1e-4 | **1e-5** |
| scheduler | 每 epoch 1 步 | 每 step，`total_steps=EPOCHS*steps_per_epoch`，warmup 50 epoch |

保持不变：CVPM 语义（同 trigger 负例剔除、构造正例剔除）、`R=1`、
`m_full=0.8`、`m_partial=0.5`、`λ_cl=0.1`、`λ_full=0.2`、`λ_partial=0.1`、
Swing 训练侧 pair、冻结数据划分与 `CODEBOOK_NUM/SIZE/DIM`。
项目 batch/epoch 预算按 Issue 保留（4096、1000 epoch），并作为
`approximate_adaptation` 写入 `parameter_alignment`。

## 1-epoch scale audit（真实入口）

| 项 | 值 |
|---|---|
| steps/epoch | 3 |
| reconstruction loss | 0.386841 |
| quantization loss | 0.001820 |
| L_cl（加权） | 0.763000 |
| L_HaMR | 0.204520 |
| grad share: reconstruction / quantization / cl / hamr | 0.9432 / 0.0018 / 0.4917 / 0.2544 |
| `normalization_checked` | true |
| 1 epoch raw collision | 0.037593（9549/9922 unique） |
| reload differing items | 0 |

辅助项梯度占比最大 0.49 < 0.9；L_cl/reconstruction=1.97 < 10，无失衡豁免需求。

## 50-epoch dynamics sentinel（真实入口，每 5 epoch）

| 项 | L0 | L1 | L2 |
|---|---|---|---|
| active codes | 164 | 249 | 252 |
| perplexity | 87.96 | 116.13 | 111.31 |
| O_pi | 0.0604 | 0.2495 | 0.3661 |
| K_eff | 16.56 | 4.01 | **2.73** |

- 三码 raw collision：epoch 5 = 0.0349 → epoch 50 = **0.1395**（阈值 0.40，未触发退化 warning）。
- 导出扩展后 unique = 9922/9922，collision = 0。
- checkpoint 重载 `differing_items=0`。
- 训练损失稳定：recon 0.380 → 0.127，L_cl ≈ 0.73，L_HaMR 0.206 → 0.162。

## 验证

- `pytest tests -q`：**46 passed, 1 warning**（新增 `test_per_batch_steps.py`，
  覆盖每 mini-batch step、每 step 重新采样 pair batch 与 scale-audit 接线；
  删除已失效的 `test_chunk_weighting.py`）。
- `python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py`：
  QuaSID `ALIGNED`，v2 证据 `355c698b77e7__3bfe52a3ba52__issue931.json`。
- 未训练正式 Stage2/Stage3；未用指标反推机制、未调参、未换 seed。

## 文件

- `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/train_rqvae.py`
- `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/train_config.py`
- `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/config/train_config.json`
- `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/tests/test_per_batch_steps.py`
- `results/research/issue931/{scale_audit,sentinel,make_evidence}.py`
- `results/research/issue931/{scale_audit,dynamics_sentinel}.json`
