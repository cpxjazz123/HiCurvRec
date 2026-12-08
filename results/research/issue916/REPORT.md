# Issue #916 — HyperVQ v2 原地重对齐、scale audit 与动力学哨兵

## 结论

HyperVQ(`TIGER_2018_hypervq_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_hypervq_rq/alignment/e4ca3ed8707f__964c006e8e85__issue916.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

per-batch + 论文 `Adam` / `lr=3e-4` 下,码本**严重坍缩**:1 epoch collision
已为 0.7267,100 epoch 只剩 **24** 个三码;这是必须保留的负结果,并触发审计的
collision 与 `K_eff` 双重 warning。

| 项 | 旧 v1(#790) | v2(#916) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| 优化器 | AdamW | **Adam** |
| lr | 1e-3 | **3e-4**(论文) |
| weight decay | 1e-4 | 1e-4(论文未披露) |
| beta | 0.25 | 0.25 |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq/`)

1. `config/train_config.json`:`LR=3e-4`、`OPTIMIZER="Adam"`;
   batch 4096、1000 epoch、L=3/K=256/dim=32、weight decay 1e-4 保持项目冻结。
2. `train_config.py`:优化器 allowlist 增加 `"Adam"`。
3. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 执行 `optimizer.step()` 与
     `scheduler.step()`;`total_steps=3000`、`warmup_steps=150`。
   - optimizer 分支新增 `torch.optim.Adam`。
   - 新增 1-epoch scale audit 钩子(`encoder.rq.decoder` 上的
     `reconstruction` / `quantization`)。
   - `train_start` 记录 `steps_per_epoch`/`total_steps`/`warmup_steps`/
     `per_batch_optimizer_step`;train 行记录 `quant`。
4. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码;
   code vector 使用论文 Eq. (9) 的切空间 `r_k[a_k]`。
5. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口
   1/100 epoch,含 checkpoint 重载。

机制实现未改:Poincaré exp/log 安全投影、unidirectional MLR logits、
Gumbel-Softmax STE、`r_k[a_k]` 代表点与作者 Eq. (1)-(9)/Algorithm 1 一致。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 论文:Adam、`lr=3e-4`、每卡 batch 128(4×A100);未披露 weight decay、
    epoch/warmup/步频、损失权重与码本初始化。
  - 项目冻结:sentence-T5 768-d、L=3/K=256/dim=32、batch 4096、
    1000 epoch、50-epoch warmup、MLP 512/256/128、weight decay 1e-4。
  - `parameter_alignment` 四键 `batch_size`/`lr`/`step_per_epoch`/
    `loss_weights` 均已登记;另列 optimizer、weight_decay、beta、epochs、
    codebook 配置。
- `scale_audit`:
  - `losses`:reconstruction **0.000508096**、quantization **0.000219878**、
    total 0.000727975。
  - `grad_norm_share`:reconstruction **0.698385**、quantization **0.301615**。
  - 尺度均衡(比值 0.433 < 10,辅助梯度占比 0.302 < 0.9),但仍写
    `normalization_checked=true` + `imbalance_note`(原始 stage1 embedding、
    作者 commitment+codebook 口径)。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.726668**(2,712/9,922 唯一) | **0.997581**(24/9,922) |
| 活跃码字 | 20 / 142 / 136 | **4 / 4 / 7** |
| perplexity | 2.041 / 28.63 / 36.13 | 1.081 / 1.795 / 1.101 |
| `O_π` | 0.73547 / 0.38070 / 0.52853 | 0.97312 / 0.83787 / 0.96880 |
| `K_eff`(σ²=Var(Z)) | 1.3597 / 2.6268 / 1.8920 | **1.0276 / 1.1935 / 1.0322** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:collision 从第 5 epoch 的 0.7975 单调升到第 100 的 0.9976;
第 75 epoch 后只剩 42 个三码,第 100 epoch 仅 24 个。审计必须同时输出
`collision > 0.40` 与 `K_eff <= 1.10` 的退化 warning(见证据 `dynamics_sentinel.risk`)。

## 独立指标

`results/research/issue916/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| σ²=Var(Z) | 0.0 |
| 切空间码向量范数 vs `r_k` | 0.0 |
| optimizer / lr / wd / beta / batch / epochs / K | 0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq/tests -q`:**14 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、论文 Adam/lr、两项
loss/梯度占比、Var(Z) 与切空间码向量诊断;原有 HyperVQ 参考测试继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... HyperVQ ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

HyperVQ 当前证据 `ALIGNED`;审计输出:

- `collision 0.998 > 0.40`
- `K_eff 1.028 <= 1.10`

两条退化 warning。历史 v1 证据保留。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue916/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_hypervq_rq/`。
坍缩结果如实记录,未调参、未重跑、未用指标反推机制缺陷。
