# Issue #911 — DIGER v2 原地重对齐、scale audit 与动力学哨兵

## 结论

DIGER(`TIGER_2018_diger_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_diger_rq/alignment/3867097baee9__181554ca3e6f__issue911.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

per-batch + 作者 `lr_id` 下没有码本塌缩:100 epoch 三码 collision 0.1700,
活跃码字 202/231/230,`K_eff` 16.17/18.81/7.57;但 uncertainty 项在 1-epoch
尺度审计中主导(批损失 98%、梯度占比 0.902),已按 v2 规则登记为失衡风险。

| 项 | 旧 v1(#775/#841) | v2(#911) |
|---|---|---|
| 每 epoch 更新步数 | 1 次(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| lr | 1e-3 | **1e-5**(作者 `lr_id`) |
| weight decay | 1e-4 | **0.05** |
| gumbel_tau | 2.0 | 2.0 |
| recon / vq / uncertainty 权重 | 1 / 1 / 1 | 1 / 1 / 1 |
| qs_beta | 0.25 | 0.25 |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq/`)

1. `config/train_config.json`:`LR=1e-5`、`WEIGHT_DECAY=0.05`;
   batch 4096、1000 epoch、L=3/K=256、`CODEBOOK_DIM=32` 保持项目冻结协议。
2. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 执行 `optimizer.step()` 与
     `scheduler.step()`;`total_steps=EPOCHS*steps_per_epoch=3000`、
     `warmup_steps=WARMUP_EPOCHS*steps_per_epoch=150`。
   - 新增 1-epoch scale audit 钩子,按 `encoder.rq.decoder` 参数分别计算
     `reconstruction`、`quantization`、`uncertainty` 的损失与梯度占比。
   - `train_start` 记录 `steps_per_epoch`/`total_steps`/`warmup_steps`/
     `per_batch_optimizer_step`;train 行记录 `quant`、`sigma`、`sigma_loss`。
   - 删除整 epoch 累积与 `chunk_loss_share` 训练路径(保留历史测试辅助函数)。
3. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码/
   `sigma` 与三码 collision。
4. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口
   1/100 epoch,含 checkpoint 重载。

机制实现未改:`AutoSigmaGumbel` 的 `s=clamp(2^σ,1e-5,100)`、
`softmax((logits+gumbels*s)/τ)`、`τ=2.0`、作者双段 uncertainty loss、
欧氏硬选择与 `codebook + beta*commitment` 均保持 #775 已验证公式。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 官方:Llama 4096-d、code_length 4、e_dim 256、batch 256、100 epoch、
    warmup 500、lr_id 1e-5、weight_decay 0.05、tau 2.0、recon/vq 1.0、
    qs_beta 0.25、每 batch 更新。
  - 项目冻结:sentence-T5 768-d、L=3、e_dim 32、batch 4096、1000 epoch、
    50-epoch warmup、MLP 512/256/128;推荐侧端到端目标与作者图像/文本解码器
    不参与 tokenizer-only 的 v2 检查。
  - `parameter_alignment` 四键 `batch_size`/`lr`/`step_per_epoch`/`loss_weights`
    均已登记,另列 weight_decay、gumbel_tau、beta、epochs、code_length、
    codebook_size、codebook_dim。
- `scale_audit`:
  - `losses`:reconstruction **0.00050880**、quantization **0.00023763**、
    uncertainty **0.0376490**、total 0.0383955。
  - `grad_norm_share`:reconstruction **0.065386**、quantization **0.032135**、
    uncertainty **0.902479**。
  - **失衡**:uncertainty/recon 标量比约 74.0(>10),uncertainty 梯度占比
    0.902(>0.9)。已写 `normalization_checked=true` + `imbalance_note`:
    重建目标是原始 stage1 embedding(未 L2 归一化),uncertainty 为作者
    `compute_uncertainty_loss` 双段调度、`reg_weight=1.0`;未调参,仅记录风险。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.040415**(9,521/9,922 唯一) | **0.170026**(8,235/9,922) |
| 活跃码字 | 256 / 256 / 256 | 202 / 231 / 230 |
| `O_π` | 0.04108 / 0.17842 / 0.33358 | 0.06183 / 0.05317 / 0.13214 |
| `K_eff`(σ²=Var(Z)) | 24.34 / 5.605 / 2.998 | **16.17 / 18.81 / 7.568** |
| `sigma`(log2 尺度) | 0.9999996 ×3 | 0.9984152 / 0.9984148 / 0.9984146 |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:collision 从第 5 epoch 的 0.0387 降至第 15 的 0.0292,随后随 cosine
衰减单调升至 0.1700;sigma 从 0.99999 缓慢降到 0.99841,未出现塌缩。
审计没有输出 collision/K_eff 退化 warning。

## 独立指标

`results/research/issue911/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| σ²=Var(Z) | 0.0 |
| `mean_sigma` 与逐层均值 | 0.0 |
| uncertainty 双段公式(4 个 task_loss × 3 个 sigma) | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 官方参数(lr/wd/beta/tau/batch/epochs/K/dim) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq/tests -q`:**16 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、作者参数、三项 loss/梯度占比、
Var(Z) 与 sigma 诊断;原有 `test_diger.py` 的 AutoSigmaGumbel 前向/反向、
uncertainty loss、三层 stack 与作者代码对照继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... DIGER ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

DIGER 当前证据 `ALIGNED`,引用 `arXiv:2601.19711` + 官方仓库 commit
`263487334a2cec5f5570048b0499a3722d089841`,以及配置文件;历史 v1 证据保留。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue911/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_diger_rq/`。
