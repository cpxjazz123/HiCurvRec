# Issue #914 — RQ-OPQ v2 原地重对齐、scale audit 与动力学哨兵

## 结论

RQ-OPQ(`TIGER_2018_rqopq_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__issue914.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

per-batch 更新后 `R^T R = I` 始终成立(最大误差 5.3e-7),100-epoch 三码
collision 0.1529;早期短暂升至 0.8796 后恢复,无退化 warning。

| 项 | 旧 v1(#841) | v2(#914) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| `orthogonalize_()` | 每 epoch 1 次 | **每 batch 1 次** |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| LR | 1e-3 | 1e-3(论文/官方未披露神经 tokenizer 口径) |
| weight decay | 1e-4 | 1e-4 |
| beta | 0.25 | 0.25 |
| 正交误差 `max|RᵀR−I|` | — | **≤ 5.3e-7** |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq/`)

1. `train_rqvae.py`
   - 新增 `train_epoch`:每 mini-batch 执行 `optimizer.step()`、
     `raw.rq.orthogonalize_()` 与 `scheduler.step()`;`total_steps=3000`、
     `warmup_steps=150`。
   - 新增 1-epoch scale audit 钩子(`encoder.rq.decoder` 上的
     `reconstruction` / `quantization`)。
   - `train_start` 记录 `steps_per_epoch`/`total_steps`/`warmup_steps`/
     `per_batch_optimizer_step`/`orthogonalize_per_batch`;train 行记录
     `quant` 与 `orth_error`;`train_end` 记录 `orth_error_final`。
   - 删除整 epoch 累积路径(保留历史测试辅助函数)。
2. `config/train_config.json`:不改变项目冻结协议
   (`LR=1e-3`、`WEIGHT_DECAY=1e-4`、`BETA=0.25`、batch 4096、1000 epoch、
   L=3/K=256/dim=32)。
3. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码,
   OPQ 两个 16-d 子空间码字经 `Rᵀ` 映回 32-d 后计算,并记录
   `max|RᵀR−I|`。
4. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口
   1/100 epoch,含 checkpoint 重载。

机制实现未改:粗层 RQ-Kmeans、可学习正交 `R`、两个 16-d PQ 码本、
`q_total=q0+Rᵀ[PQ1;PQ2]`、STE 与作者公式一致。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 官方是**非梯度** RQ-Kmeans + FAISS `OPQ2,IVF1,PQ2x8`;未披露神经
    tokenizer 的 batch/lr/step/loss weights。
  - 候选是 PyTorch RQ-VAE:coarse 256×32、可学习 32×32 正交旋转、
    两个 256×16 PQ 码本、项目 MLP decoder;IVF1 centroid 固定为 0
    (论文公式无 centroid)。
  - `parameter_alignment` 四键 `batch_size`/`lr`/`step_per_epoch`/
    `loss_weights` 均已登记,paper 侧标注 "not disclosed";另列
    weight_decay、beta、epochs、codebook_dim/size/num、hidden_sizes。
- `scale_audit`:
  - `losses`:reconstruction **0.000502927**、quantization **0.0000182853**、
    total 0.000521212。
  - `grad_norm_share`:reconstruction **0.985710**、quantization **0.014290**。
  - 两项均衡(比值约 0.036 < 10,辅助梯度占比 0.014 < 0.9),但仍写入
    `normalization_checked=true` + `imbalance_note`(原始 stage1 embedding、
    作者 codebook+beta*commitment 口径)。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.042129**(9,504/9,922 唯一) | **0.152893**(8,405/9,922) |
| 活跃码字 | 256 / 255 / 255 | 77 / 216 / 220 |
| perplexity | 166.00 / 186.18 / 188.27 | 55.46 / 134.45 / 137.96 |
| `O_π` | 0.04384 / 0.28646 / 0.27316 | 0.04137 / 0.41505 / 0.44238 |
| `K_eff`(σ²=Var(Z)) | 22.81 / 3.491 / 3.661 | **24.17 / 2.409 / 2.261** |
| `max|RᵀR−I|` | 3.94e-7 | **4.22e-7** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:collision 在第 10 epoch 达到峰值 0.8796,随后单调恢复至 0.1529;
`R^T R = I` 在 100 epoch 内保持在 5.3e-7 以下。审计无 collision/K_eff
退化 warning。

## 独立指标

`results/research/issue914/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| σ²=Var(Z) | 0.0 |
| 初始 `max|RᵀR−I|` | 4.87e-7 |
| 3 步 per-batch 训练后 `max|RᵀR−I|` | 3.71e-7 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 冻结参数(lr/wd/beta/batch/epochs/dim/K) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq/tests -q`:**10 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、每 batch
`orthogonalize_`(计数 3/3)、正交误差、两项 loss/梯度占比、Var(Z) 诊断;
原有 `test_rqopq.py` 与作者 FAISS/公式对照继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... RQ-OPQ (OneSearch) ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

RQ-OPQ 当前证据 `ALIGNED`,引用 `arXiv:2509.03236` + 官方仓库 commit
`1fbb444bad60d0548d022089981ebc4629a1afe9`;历史 v1 证据保留。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue914/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/`。
