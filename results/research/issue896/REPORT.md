# Issue #896 — HypRQ-VAE v2 re-alignment, scale audit and dynamics sentinel

## 结论

HypRQ-VAE(`TIGER_2018_hyprq_rq`)按 v2 标准重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_hyprq_rq/alignment/38e66a6cde4b__1fe4e379f07a__issue896.json`。
正式 1000-epoch Stage2 / Stage3 **未启动**(本 Issue 禁止)。

| 项 | 旧 v1(#745) | v2(#896) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器口径 | `total_steps=EPOCHS*len(loader)`,实际每 epoch 只 step 一次 | 每 batch `scheduler.step()`;`total_steps=1000*3`、`warmup_steps=50*3` |
| 优化器 | AdamW | **Adam**(官方 `RiemannianAdam` 的欧氏参数等价路径) |
| weight decay | 1e-4 | **0.0**(官方) |
| lr / beta / quant weight / clip | 1e-3 / 0.25 / 1.0 / 1.0 | 1e-3 / 0.25 / 1.0 / 1.0 |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq/`)

1. `config/train_config.json` + `train_config.py`
   - `OPTIMIZER="Adam"`、`WEIGHT_DECAY=0.0`;校验器允许 `Adam`。
   - `LR=1e-3`、`BETA=0.25`、`GRADIENT_CLIP_NORM=1.0`、batch 4096、1000 epoch、
     L=3、K=256 保持项目冻结协议。
2. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 执行 `optimizer.step()` 与 `scheduler.step()`;
     `total_steps = EPOCHS * steps_per_epoch`、`warmup_steps = WARMUP_EPOCHS * steps_per_epoch`。
   - 新增 1-epoch `scale_audit` 钩子:记录 `reconstruction` 与 `quantization` 两项
     loss 标量及其在 `encoder.rq.decoder` 上的梯度范数占比。
   - `train_start` 记录 `steps_per_epoch/total_steps/warmup_steps/per_batch_optimizer_step/
     scheduler/optimizer_name/quant_loss_weight`;train 行同时记录 `quant`。
   - 修复原文件 `train_start` 行尾被截断成 `…` 的语法错误(该树此前无法 import)。
3. `diagnostics.py`:按 **σ²=1.0×Var(Z)** 计算每层 `O_π`、`K_eff`、perplexity、
   活跃码字和三码 collision;`O_π` 使用 Poincaré 码本距离(机制实际度量)。
4. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口 1 epoch
   与 100 epoch(每 5 epoch 评估),含 checkpoint 重载一致性。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 论文/官方:lr 1e-3、weight decay 0.0、Adam/RiemannianAdam、grad clip 1.0、
    β=0.25、quant_loss_weight=1.0;`step_per_epoch` 为每 mini-batch。
  - 项目冻结:batch 4096(official 2048)、1000 epoch(official 5000)、
    MLP 512/256/128(official 2048…64)、stage1 sentence-T5 embedding、
    50-epoch warmup + 线性衰减(official 默认 StepLR)、末层 Sinkhorn 继承基线。
  - `parameter_alignment` 含四个核心键 `batch_size`/`lr`/`step_per_epoch`/
    `loss_weights`,逐项给出 paper/candidate 或 reason。
- `scale_audit`:
  - `losses`:reconstruction **0.000504912**、quantization **2.12513e-05**、
    total 0.000526163。
  - `grad_norm_share`:reconstruction **1.00029**、quantization **0.01839**。
  - 主项存在,量化/重建标量比 0.042 <10,量化梯度占比 0.018 <0.9;
    仍写 `normalization_checked=true` + `imbalance_note`(MSE 输入口径核查)。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.030236**(9,622/9,922 唯一) | **0.070349**(9,224/9,922) |
| 活跃码字 | 256 / 253 / 256 | **125 / 177 / 256** |
| perplexity | 204.9 / 153.4 / 164.2 | 86.2 / 105.9 / 248.2 |
| `O_π` | 0.00628 / 0.01833 / 0.03944 | 0.01443 / 0.05007 / 0.16891 |
| `K_eff`(σ²=Var(Z)) | 159.2 / 54.6 / 25.4 | **69.3 / 20.0 / 5.92** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

100 epoch 趋势:第 10 epoch collision 峰值 0.8709,随后回落到 0.0703;
末层 256 个码字全部使用,前两层仍有部分未用(125/177),作为实验记录保留。
`collision ≤0.40`、`K_eff >1.1`,v2 审计不输出退化 warning。

## 独立指标(全部为 0 或有限)

`results/research/issue896/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| Poincaré exp/log、Möbius 加/减、距离闭式 | 2.98e-8 |
| 双曲最近码字 + commitment/codebook MSE + STE | 7.45e-9 |
| 双曲残差递推 `r−code` / `q+code` | 7.45e-9 |
| `L_rec + 1.0·mean(codebook+0.25·commitment)` | 1.67e-9 |
| `σ²=Var(Z)` | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 官方参数(lr/wd/beta/batch/epochs/K/quant weight) | 0 |
| 量化器反向有限 | true |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq/tests -q`:**16 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch 更新、两项 loss/梯度占比、
官方参数、Var(Z) 与 per-level 诊断;原有 `test_hyprq.py` / `test_chunk_weighting.py`
继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... R3-VAE, HypRQ-VAE, GRIT ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

HypRQ-VAE 已注册进 `results/research/issue354/ACCEPTANCE.json` 的 mechanism 列表;
当前证据 `ALIGNED`,引用 `arXiv:2609.03369v1` + 官方仓库 commit
`1774564fe89e816e0de56efd9a495b9541a85793`,历史 #745 证据保留。

## 约束

未启动正式 Stage2/Stage3;所有产物仅在 `results/research/issue896/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_hyprq_rq/`。
