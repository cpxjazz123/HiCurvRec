# Issue #817 — HiD-VAE v2 重对齐（per-batch 更新、参数耦合与量级审计）

## 目标

按 `.agent/skills/ten-mechanism-repro/SKILL.md` v2（`d2232b893`）在固定 ARM
`stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq/` 原地修正 #811 的三项失配：

1. 旧训练循环把 `optimizer.step()` 放在 batch 循环外，每 epoch 仅 1 次；
2. 旧常量强制 per-rank 4096 / LR 1e-3，与论文 Stage 1 的 batch 128 / LR 3e-4 不符；
3. 缺少 1-epoch 量级审计与 50–100 epoch 动力学哨兵。

## 改动

- `train_rqvae.py`：`BATCH_SIZE_PER_RANK=128`、`LR=3e-4`；`optimizer.step()` /
  `scheduler.step()` 移入 batch 循环，每 epoch 78 步（9,892 个训练商品）；warmup/decay
  按优化步计，`SCHEDULE_EPOCHS=1000` 独立于哨兵实际跑到的 epoch。
- `train_epoch`：逐步更新 + 可选 1-epoch 量级采集（`encoder/rq/decoder` 上逐项梯度范数）。
- `hidvae.codebook_diagnostics`：逐层活跃码数、perplexity、`O_pi`/`K_eff`（经验先验，
  `sigma2=1.0`，与 DRQ 家族诊断同一定义）。
- `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`：真实入口的 1-epoch
  审计与 100-epoch 哨兵（均非正式 Stage2）。
- `scripts/verify_reload.py`：可选 run 目录，用于 #817 checkpoint 重载核对。
- `tests/test_hidvae.py`：新增 3 个红→绿用例（论文 batch/LR 常量、per-batch step 计数、
  码本诊断独立公式）。

## 验证

- `pytest tests -q` → **17 passed**（原 14 + 新增 3）。
- 1-epoch 真实入口量级审计（`results/research/issue817/scale_audit.json`）：
  `recon=0.186692`、`codebook=commit=5.598208`、`align=11.028521`、`pred=13.526629`、
  `unique=0.056526`；`grad_norm_share`：`align=0.997`、`recon=0.067`、`pred=0.061`、
  `commit=0.0035`、`codebook=0.00084`、`unique=0.0`（encoder+rq+decoder，前 5 个 batch
  均值）。输入 `sentence_t5` 均方 L2 范数 0.3838。
- 失衡按 v2 §5.2 记为结构化核查：`normalization_checked=true` + 口径说明（L_recon 是
  论文的 768 维平方 L2 均值，不是逐元素 MSE；InfoNCE/focal 的对数似然量级 O(10) 是
  论文自身的单位与权重所致）。该结论写入证据 `imbalance_note`。
- 100-epoch 动力学哨兵（`results/research/issue817/dynamics_sentinel.json`）：
  collision 从 0.976（epoch 10）降到 0.653（epoch 100），仍 > 0.40；L1/L2/L3 活跃码
  10/45/256（各 256）；perplexity 9.39/37.15/214.73；`O_pi` 0.1176/0.1464/0.3269，
  `K_eff` 8.51/6.83/3.06。审计因此输出码本退化 warning；`K_eff` 未触发 ≤1.1 规则。
  退化与近似适配一致：无原生 categories/tag 文本，32 个 L1 语义目标覆盖 256 个码，
  且 `L_align` 占核心梯度 0.997。正式全链（另行授权）前必须先排查。
- checkpoint 重载：`results/research/issue817/run/reload.json` → `differing_items=0`。
- 对齐证据 `.../TIGER_2018_hidvae_rq/alignment/8e68110ddb6a50abc2b57249615817f8e748f2d0__noconfig__issue817.json`
  （`schema: genrec.alignment/2`，paper path，10 个 behavior 全 passed）。
- `audit_ten.py` → **ALIGNED (20/20)**，HiD-VAE 为当前 `ALIGNED`，告警为上述
  collision warning。

## 未做

- 未启动 1000-epoch 正式 Stage2 或 Stage3（Issue #817 禁令）；正式实跑需另行授权。
