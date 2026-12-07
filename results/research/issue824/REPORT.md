# Issue #824 — LETTER v2 重对齐（官方 RQ-VAE 参数、per-batch 更新与量级审计）

## 官方仓库核对（`HonghuiBao2000/LETTER @ 8d0154e28de37d`）

- `RQ-VAE/train_tokenizer.sh`：`--alpha 0.01`（CF）、`--beta 0.0001`（diversity）；`main.py` 默认 `batch_size=1024`、`lr=1e-3`、AdamW `weight_decay=1e-4`、`loss_type=mse`、`quant_loss_weight=1.0`、`e_dim=32`、`sk_epsilons=[0,0,0,0.003]`。
- `trainer.py::_train_epoch`：`optimizer.zero_grad/backward/step` 全在 batch 循环内；**无 scheduler**、无 warmup。
- `models/rqvae.py::compute_loss`：`loss = MSE(out, xs) + 1.0*quant_loss + alpha*CF_loss`。
- `models/vq.py`：每层 `loss = codebook MSE + mu*commitment MSE + beta*diversity`，`mu=0.25` 默认；`ResidualVectorQuantizer` 取每层均值；diversity 为约束 KMeans 的同簇码字对比（自码字 mask，pre-STE，码本梯度）。
- `models/rqvae.py::CF_loss`：量化向量与 batch CF 行的**原始内积** cross-entropy，无 L2 归一化、无温度（τ=1）。
- 论文：4 层码本、μ=0.25、α 搜索含 0.01、β=1e-4 足够。冻结边界保留 3 层码本；其余按作者代码。

## 改动

- `config/train_config.json`：`BATCH_SIZE_PER_RANK=1024`、新增 `SCHEDULE_EPOCHS=1000`、`LR_SCHEDULE="none"`、`WARMUP_EPOCHS=0`；`LR=1e-3`、`BETA=0.25` 保持（官方值）。
- `letter2.py`：`COEFF_COLLAB=0.01`、`COEFF_DIV=0.0001`（原 0.10 / 0.01）；`auxiliary_loss` 返回加权分项；新增 `O_pi`/`K_eff`/perplexity 码本诊断。
- `train_rqvae.py`：`SINGLE_CARD_BATCH=1024`；`optimizer.step()`/`scheduler.step()` 移入 batch 循环（10 步/epoch）；scheduler 按 `LR_SCHEDULE` 取常数（作者无 scheduler）；新增 1-epoch 逐项梯度采集与 eval 期逐层动力学记录。
- `train_config.py`：校验 `SCHEDULE_EPOCHS` / `LR_SCHEDULE`。
- 新增 `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`、`scripts/verify_reload.py`。
- `tests/test_letter5.py`：新增 4 个红→绿用例（官方配置、官方 α/β、per-batch step、码本诊断），并把 aux 接口改为三元组。

## 验证

- `pytest tests -q` → **12 passed**（`results/research/issue824/PYTEST.txt`）。
- 独立参考指标（`results/research/issue824/alignment_metrics.json`）：MSE、quantization、CF、diversity、联合加权、码本诊断最大误差全部 **0**；`steps_per_epoch=10`、`per_batch_optimizer_step=true`。
- 1-epoch 量级审计（batch 1024、常数 LR、per-batch）：
  - raw：`reconstruction=3.42e-4`、`quantization=3.95e-4`、`collab=6.898`、`div=5.540`、`total=0.07027`
  - 加权核心梯度占比：**reconstruction 0.8907**、quantization 0.3292、**collab 0.2314**、div 0.0004（总范数 1.488e-3）
  - 原始 CE/MSE 比值 >10 触发 v2 标量失衡规则，已按 §5.2 写 `normalization_checked=true` + `imbalance_note`：CE 的 log(1024)≈6.93 与 MSE 3e-4 的单位差异，官方 α=0.01 后 0.0690；CF 梯度占比 0.231<0.9，辅助项未主导；重建使用作者 `F.mse_loss`（非平方 L2），CF 原始内积无归一化。
- 100-epoch 动力学哨兵：collision **0.533（epoch 5）→ 0.106（epoch 100）**；逐层活跃码 **57 / 256 / 256**；perplexity 19.51 / 214.60 / 226.96；`O_pi` 0.098 / 0.866 / 0.959；`K_eff` **10.19 / 1.154 / 1.043**。`K_eff ≤ 1.1`（L3）触发码本塌缩/过平滑 warning（不改变 verdict）；正式全链前需先排查 L1 仅 57 码与 L2/L3 几何。
- checkpoint 重载：`differing_items=0`（`results/research/issue824/run/reload.json`）；checkpoint 内 `letter.coeff_collab=0.01`。
- v2 证据（`schema: genrec.alignment/2`，`alignment.path: "code"`，8/8 behaviors passed）：
  `results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/189143ec0e68__065134ee8433__issue824.json`
- `audit_ten.py` → **ALIGNED (20/20)**；LETTER 当前 `ALIGNED`，warning 为上述 `K_eff` warning。

## 说明

- 近似适配（已写入 `information_loss`）：官方 4 层码本 / 仅末层 Sinkhorn / LLaMA-7B 768-d 语义嵌入 / 32-d SASRec CF；本树冻结为 3 层码本、全层 Sinkhorn、sentence-T5 768-d、64-d collab 经固定正交 32→64 映射。三个正则公式与 α/β/μ 均按作者代码。
- 按 Issue #824 未启动完整 1000-epoch Stage2 或 Stage3。
