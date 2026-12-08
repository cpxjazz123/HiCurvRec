# Issue #908 — SDQ-VAE v2 re-alignment, scale audit and dynamics sentinel

## 结论

SDQ-VAE(`TIGER_2018_sdq_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_sdq_rq/alignment/ce5da5184873__0ba76151c6e3__issue908.json`。
正式 1000-epoch Stage2 / Stage3 未启动。

100 epoch 哨兵仍出现超过门槛的三码碰撞(0.4278),已作为负动力学结果记录,并触发
v2 审计的 collision warning。

| 项 | 旧 v1(#762) | v2(#908) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | 每 epoch 一次 step | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| lr | 1e-3 | **5e-4** |
| weight decay | 1e-4 | **0.0** |
| commit weight | 0.25 | **1.0** |
| 重建损失 | 逐元素 `F.mse_loss`(D=768 倍偏小) | **逐商品平方 L2 和 / items** |
| 输入/解码器 | 未归一化 | **中心化 + L2 归一化 / 解码器 L2 归一化** |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/`)

1. `config/train_config.json`
   - `LR=5e-4`、`WEIGHT_DECAY=0.0`、`BETA=1.0`;batch 4096、1000 epoch、
     L=3、K=256、AdamW、clip 1.0 保持项目冻结协议。
2. `losses/reconstruction.py`
   - `((x_hat - x) ** 2).sum(-1).mean()`,等价于作者
     `MSELoss(reduction="sum") / len(items)`。
3. `model/model.py`
   - SDQ decoder 输出 `F.normalize(..., dim=-1)`,与作者一致。
4. `train_rqvae.py`
   - `load_embeddings` 做逐维中心化 + 逐商品 L2 归一化。
   - 新增 `train_epoch`:每 mini-batch `optimizer.step()` 与 `scheduler.step()`;
     `total_steps=EPOCHS*steps_per_epoch`、`warmup_steps=WARMUP_EPOCHS*steps_per_epoch`。
   - 新增 1-epoch audit 钩子,记录 reconstruction/quantization loss 与
     `encoder.rq.decoder` 梯度范数占比;train 行记录 `quant`。
5. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码/三码 collision。
6. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口 1/100 epoch,
   含 checkpoint 重载。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 官方:AdamW、lr 5e-4、wd 0.0、commit_weight 1.0、每 batch 更新、
    逐商品平方 L2、输入中心化+L2、解码器 L2。
  - 项目冻结:batch 4096(official 256)、1000 epoch(official 200)、
    L=3/K=256、MLP 512/256/128、50-epoch warmup + 线性衰减。
  - `parameter_alignment` 四键 `batch_size`/`lr`/`step_per_epoch`/`loss_weights`
    均已逐项登记。
- `scale_audit`:
  - `losses`:reconstruction **2.005079**、quantization **0.032439**、total 2.037518。
  - `grad_norm_share`:reconstruction **0.999887**、quantization **0.0174703**。
  - 标量比 0.0162 <10,量化梯度占比 <0.9;`normalization_checked=true` +
    `imbalance_note` 已记录。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.029530**(9,629/9,922 唯一) | **0.427837**(5,677/9,922) |
| 活跃码字 | 256 / 256 / 255 | **75 / 60 / 256** |
| perplexity | 217.6 / 217.8 / 197.7 | 39.7 / 36.2 / 244.5 |
| `O_π` | 0.04257 / 0.10347 / 0.01232 | 0.69765 / 0.19090 / 0.06390 |
| `K_eff`(σ²=Var(Z)) | 23.49 / 9.66 / 81.16 | **1.43 / 5.24 / 15.65** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:第 20 epoch collision 峰值 0.8062,随后回落到第 100 epoch 0.4278;
第一层活跃码降到 75,`K_eff` 1.43(>1.1)。审计输出 `collision > 0.40`
退化 warning,未触发 `K_eff <= 1.1` warning。

## 独立指标

`results/research/issue908/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| 逐商品平方 L2 = `MSELoss(sum)/items` | 2.86e-6(阈值 1e-5) |
| 图对称 + 自环 | true |
| 前向/反向有限 | true |
| commit_weight | 1.0 |
| σ²=Var(Z) | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 官方参数(lr/wd/commit/batch/epochs/K) | 0 |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/tests -q`:**8 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、逐商品平方 L2、官方参数、
Var(Z) 诊断;原 `test_sdq.py` 的图/扩散/重载用例继续通过。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... SDQ-VAE ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

SDQ-VAE 当前证据 `ALIGNED`,引用 `arXiv:2612.01219` + 官方仓库 commit
`7c1eff47dd398beb2061d56236104bed382adad1`;历史 #762 证据保留。
审计对 100-epoch collision 0.428 输出退化 warning。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue908/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_sdq_rq/`。
