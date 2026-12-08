# Issue #917 — CoST v2 原地重对齐、scale audit 与动力学哨兵

## 结论

CoST(`TIGER_2018_cost3_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_cost3_rq/alignment/9a6a261c08ec__74e8de6146ca__issue917.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

per-batch + 论文 `Adam` / `lr=1e-4` 下,50-epoch 哨兵的三码 collision 为 0
(唯一三码分配保证),`K_eff` 为 2.88/5.48/4.83,审计无退化 warning。
但 **level-0 码本只剩 5/64 个活跃码**,唯一三码去重把 L1 坍缩隐藏在 collision=0
之后,已作为风险写入证据。

| 项 | 旧 v1(#657) | v2(#917) |
|---|---|---|
| 每 epoch 更新步数 | 1 次(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| 优化器 | AdamW | **Adam** |
| lr | 1e-3 | **1e-4**(论文) |
| weight decay | 1e-4 | 1e-4(论文未披露) |
| beta / tau / cost 权重 | 0.25 / 0.1 / 0.1 | 0.25 / 0.1 / 0.1 |
| 目标组合 | `L_mse + 2 L_rq + 0.1 L_cl` | 同论文 |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/`)

1. `config/train_config.json`:`LR=1e-4`、`OPTIMIZER="Adam"`;batch 4096、
   1000 epoch、hidden 512/256/128、K=64×3、dim=96、beta=0.25 保持论文/项目冻结。
2. `train_config.py`:优化器 allowlist 增加 `"Adam"`。
3. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 执行 `optimizer.step()` 与
     `scheduler.step()`;`total_steps=3000`、`warmup_steps=150`。
   - optimizer 分支新增 `torch.optim.Adam`。
   - 每次 epoch 窗口重新计算唯一三码分配;每个 mini-batch 使用当前参数下的
     `forced_codes` 前向(epoch 内保持一次分配,窗口边界更新)。
   - 新增三项 loss/梯度审计(`reconstruction`、`quantization`、`cost`);
     `quantization` 的梯度项带目标系数 2.0。
   - `train_start` 记录 per-batch 契约;train 行记录 `quant`、`cost`。
4. `diagnostics.py`:σ²=1.0×Var(Z),使用与导出相同的唯一三码
   (`item_ids=global row order`)计算逐层 `O_π`/`K_eff`/perplexity/活跃码。
5. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口
   1/50 epoch,含 checkpoint 重载。

机制实现未改:`losses/cost.py` 的 Eq. (4) 批内余弦 InfoNCE(`τ=0.1`)、
`losses/__init__.py` 的 `0.1 L_cl + 2 L_rq + L_mse`、共享码本与唯一三码导出。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 论文:Adam、lr 1e-4、batch 256、hidden 512/256/128、K=64、dim=96、
    `α=0.1`、`β=0.25`、`τ=0.1`;未披露 weight decay、epoch 预算与初始化。
  - 项目冻结:batch 4096、1000 epoch、50-epoch warmup、weight decay 1e-4;
    共享码本/KMeans 初始化沿用项目实现。
  - `parameter_alignment` 四键均已登记:`batch_size` 256→4096、`lr` 1e-4、
    `step_per_epoch` per-batch 3/epoch、`loss_weights`
    reconstruction 1.0 / quantization 2.0 / cost 0.1;另列 optimizer、
    weight_decay、beta、tau、epochs、hidden、codebook。
- `scale_audit`:
  - `losses`:reconstruction **0.406998**、quantization **0.119222**、
    cost **0.555605**。
  - `grad_norm_share`:reconstruction **0.656505**、quantization **0.272122**
    (含系数 2.0)、cost **0.071373**。
  - 三项均衡,无 >0.9 或 >10 比值;仍写 `normalization_checked=true` +
    `imbalance_note`(原始 stage1 embedding、F.mse_loss、作者 cost 权重 0.1)。
- `dynamics_sentinel`:50 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 50-epoch 结果

| 指标 | 1 epoch | 50 epoch |
|---|---|---|
| collision(唯一三码) | **0.0**(9,922/9,922) | **0.0**(9,922/9,922) |
| 活跃码字 | 64 / 29 / 35 | **5 / 64 / 64** |
| perplexity | 48.27 / 16.06 / 22.54 | 3.114 / 63.09 / 63.17 |
| `O_π` | 0.02862 / 0.09110 / 0.06214 | 0.34714 / 0.18237 / 0.20708 |
| `K_eff`(σ²=Var(Z)) | 34.94 / 10.98 / 16.09 | **2.881 / 5.483 / 4.829** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

50-epoch 末尾 recon 0.1497、quant 0.1600、cost 0.5203;L1 活跃码从 64 降到 5,
但唯一三码分配始终给出 9,922 个不同三码,因此 v2 collision 指标为 0。
审计未输出 warning;证据的 `dynamics_sentinel.risk` 明确记录 L1 坍缩。

## 独立指标

`results/research/issue917/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| σ²=Var(Z) | 0.0 |
| Eq. (4) cost 公式 | 0.0 |
| cost 权重 / 温度 / quant 系数 | 0.1 / 0.1 / 2.0 |
| optimizer / lr / wd / beta / batch / epochs / dim / K | 0 |
| 每 epoch optimizer/scheduler 步数(2/2 in tiny; real 3/3) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/tests -q`:**17 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、Adam/lr、三项 loss/梯度、
cost 公式与 Var(Z);原有 CoST 组、共享码本、唯一三码、首窗口与 STE 测试继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... CoST ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

CoST 当前证据 `ALIGNED`,无退化 warning(但 L1 坍缩已记录在 risk);历史 v1 证据保留。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue917/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_cost3_rq/`。
坍缩/风险如实记录,未调参、未重跑、未用指标反推机制缺陷。
