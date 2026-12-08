# Issue #910 — SimVQ / SimRQ v2 re-alignment, scale audit and dynamics sentinel

## 结论

SimVQ / SimRQ(`TIGER_2018_simrq_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_simrq_rq/alignment/926d13cfe579__097d30545718__issue910.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

per-batch + 作者学习率下出现完全码本塌缩:第 5 epoch 只剩 3 个三码,100 epoch
只剩 **1** 个三码;这是必须保留的负结果,并触发审计的 collision 与 `K_eff` 双重 warning。

| 项 | 旧 v1(#766) | v2(#910) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| lr | 1e-3 | **1e-4** |
| beta | 0.25 | 0.25 |
| commit_weight | 1.0 | 1.0 |
| 权重衰减 | 1e-4 | 1e-4(项目冻结;作者配置未设置) |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/`)

1. `config/train_config.json`: `LR=1e-4`;`BETA=0.25`、batch 4096、1000 epoch、
   L=3、K=256、AdamW、clip 1.0、weight decay 1e-4 保持项目冻结协议。
2. `train_rqvae.py`
   - 新增 `train_epoch`:每 mini-batch 执行 `optimizer.step()` 与 `scheduler.step()`;
     `total_steps=EPOCHS*steps_per_epoch`、`warmup_steps=WARMUP_EPOCHS*steps_per_epoch`。
   - 新增 1-epoch scale audit 钩子,记录 reconstruction/quantization loss 与
     `encoder.rq.decoder` 梯度范数占比;train 行记录 `quant`。
3. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码/三码 collision。
4. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口 1/100 epoch,
   含 checkpoint 重载。

量化实现未改:冻结高斯基底 + 可学习 `nn.Linear` 投影、硬最近码、
`beta=0.25` 置于 commitment 项(`legacy=False`),与官方 `quantize.py` 一致。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 官方:lr 1e-4、beta 0.25、commit_weight 1.0、每 batch 更新、frozen Gaussian base。
  - 项目冻结:batch 4096(官方 256)、1000 epoch、L=3/K=256、
    MLP 512/256/128、50-epoch warmup + 线性衰减、weight decay 1e-4。
  - `parameter_alignment` 四键 `batch_size`/`lr`/`step_per_epoch`/`loss_weights`
    均已登记,另列 beta 与 commit_weight。
- `scale_audit`:
  - `losses`:reconstruction **0.00129526**、quantization **0.0336886**、total 0.0349839。
  - `grad_norm_share`:reconstruction **0.149706**、quantization **0.990077**。
  - **失衡**:quant/recon 标量比约 26.0(>10),quantization 梯度占比 0.990(>0.9)。
    已按要求写 `normalization_checked=true` + `imbalance_note`(原始 stage1 embedding
    未 L2 归一化、quant 为作者 commitment+codebook 对、beta/commit_weight 已核对);
    未调参,仅记录风险。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.999496**(5/9,922 唯一) | **0.999899**(1/9,922) |
| 活跃码字 | 3 / 4 / 5 | **1 / 1 / 1** |
| perplexity | 1.025 / 1.028 / 1.028 | 1.000 / 1.000 / 1.000 |
| `O_π` | 0.99277 / 0.99276 / 0.99276 | 1.000 / 1.000 / 1.000 |
| `K_eff`(σ²=Var(Z)) | 1.0073 / 1.0073 / 1.0073 | **1.000 / 1.000 / 1.000** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:第 5 epoch 已只剩 3 个三码,epoch 20 为 6 个,epoch 55 起固定为 1 个;
100 epoch 三层各只用 1 个码。审计同时输出 `collision > 0.40` 与
`K_eff <= 1.10` 的退化 warning。

## 独立指标

`results/research/issue910/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| 冻结高斯基底(`requires_grad=False`) | true |
| 基底采样 std vs `dim^-0.5` | 0.0997(初值采样误差,诊断) |
| 码本 = `embedding_proj(embed.weight)` | 0.0 |
| beta 位置 `beta*commitment + codebook` | 0.0 |
| 总损失 = reconstruction + quantization | 4.47e-8 |
| σ²=Var(Z) | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 官方参数(lr/beta/commit/batch/epochs/K) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/tests -q`:**7 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、作者参数、两项 loss/梯度占比、
Var(Z) 诊断;原有 SimVQ 测试继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... SimRQ / SimVQ ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

SimRQ / SimVQ 当前证据 `ALIGNED`,引用 `arXiv:2411.02038` + 官方仓库 commit
`d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70`;历史 v1 证据保留。
审计对 100-epoch collision 1.000 与 K_eff 1.000 输出双重退化 warning。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue910/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_simrq_rq/`。
