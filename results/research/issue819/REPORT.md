# Issue #819 — MME-SID v2 重对齐（官方 MM-RQ-VAE 参数、per-batch 更新与量级审计）

## 官方仓库核对（`Applied-Machine-Learning-Lab/MME-SID @ 691b4604d548`）

- `MM-RQ-VAE/train_tokenizer_MM.sh`：`--batch_size 1024`、`--lr 2e-4`、`--loss_type mmd`、`--recon 3`；`--align 0.01`、`--quant_loss_weight 1.0`、`--weight_decay 1e-4` 取 argparse 默认。
- `trainer_new_mm.py::_train_epoch`：`optimizer.zero_grad()` / `loss.backward()` / `optimizer.step()` 均在 batch 循环内，即 per-batch 更新。
- `rqvae_mm.py::compute_loss`：`recon*loss_recon + quant_loss_weight*(ΣRQ) + align*(InfoNCE_c-t + InfoNCE_c-v)`；`align` 同时作为 `VectorQuantizer(mu=...)`，即 commitment 权重。
- MMD：`MultipleKernelMaximumMeanDiscrepancy([GaussianKernel(alpha=2**-1)])`，tllib/dalib 的 running `sigma^2 = alpha * mean pairwise squared distance` + `2/(B-1)` 对角修正。
- InfoNCE：`info_nce.InfoNCE` 包默认 `temperature=0.1`，cosine、batch 内对角正样本。
- 论文/代码差异（已在证据记录）：论文附录 `α=1, β=1e-3`，代码 `mu=align=0.01`；论文 Eq. (8) 的 `L_Recon` 无系数，官方脚本 `--recon 3`。按 Issue #819 以作者代码为准。

## 改动

- `config/train_config.json`：`BATCH_SIZE_PER_RANK=1024`、`LR=2e-4`、`BETA=0.01`（RQ commitment `mu`）、新增 `SCHEDULE_EPOCHS=1000`。
- `mme_sid.py`：`RECON_WEIGHT=3.0`；`MMELoss` 返回 `(total, stats, weighted_terms)`；新增 `O_pi`/`K_eff`/perplexity 码本诊断；删除 per-batch 更新后不再使用的 `chunk_loss_share`。
- `train_rqvae.py`：`optimizer.step()`/`scheduler.step()` 移入 batch 循环（10 步/epoch，9,892 商品）；warmup/decay 按优化步计；新增 1-epoch 逐项梯度采集与 eval 期逐层动力学记录。
- `train_config.py`：校验 `SCHEDULE_EPOCHS`。
- 新增 `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`；`scripts/verify_reload.py` 支持显式 run 目录。
- `tests/test_mme_sid.py`：新增 4 个红→绿用例（官方 batch/LR/BETA/SCHEDULE 常量、官方 loss 权重、per-batch step 计数、码本诊断独立公式），删除 chunk-share 用例。

## 验证

- `pytest tests -q` → **9 passed**（`results/research/issue819/PYTEST.txt`）。
- 独立参考指标（`results/research/issue819/alignment_metrics.json`）：MK-MMD forward/grad 误差 1.21e-8，InfoNCE 0，双分支 RQ 1.19e-7，总损失 4.77e-7、参数梯度 1.19e-7，码本诊断 0。
- 1-epoch 量级审计（batch 1024、per-batch）：`recon=1.1534`（main MMD 0.7340 + collab 0.4194）、`quant=0.0006`、`align=7.2662`（τ=0.1、batch 1024）。按官方权重 `recon×3`、`align×0.01` 后的核心梯度范数：recon 7.3354、align 0.2234、quant 0.0003，总 7.3365；加权占比 recon **0.9999**、align **0.0305**、quant 4.3e-5。辅助项未主导（<0.9），原始 loss 比值 align/recon=6.3（<10）；`normalization_checked=true` + 口径说明写入证据。
- 100-epoch 动力学哨兵：collision 从 0.418（epoch 5）→ 0.99（epoch 10–50）→ **0.3906**（epoch 100）；逐层活跃码 **7/190/251**，perplexity **6.59/130.04/160.79**，`O_pi` 0.937/0.964/0.993，`K_eff` **1.067/1.038/1.007**；辅助协同分支活跃码 3/3/9。`K_eff ≤ 1.1` 触发码本塌缩/过平滑 warning（不改变 verdict）；正式全链前需先排查。
- checkpoint 重载 `differing_items=0`（`results/research/issue819/run/reload.json`）。
- v2 证据（`schema: genrec.alignment/2`，`alignment.path: "code"`，7/7 behaviors passed）：
  `results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/5bf6b3499eb9__610c8e117932__issue819.json`。
- `audit_ten.py` → **ALIGNED (20/20)**；MME-SID 当前 `ALIGNED`，warning 为上述 K_eff warning。

## 未做

- 未启动 1000-epoch 正式 Stage2 或 Stage3（Issue #819 禁令）；正式实跑需另行授权。
