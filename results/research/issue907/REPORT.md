# Issue #907 — GHRQ-VAE v2 re-alignment, scale audit and dynamics sentinel

## 结论

GHRQ-VAE(`TIGER_2018_geohrq_rq`)的 v2 原地重对齐完成,机制判定 **ALIGNED**;
证据 = `results/research/issue354/mechanism_evidence/TIGER_2018_geohrq_rq/alignment/11e940de632c__17e040af9d4a__issue907.json`。
正式 1000-epoch Stage2 / Stage3 **未启动**(本 Issue 禁止)。

按论文/官方推荐脚本的 per-batch 更新与损失权重训练到 100 epoch 时出现
**严重码本塌缩**,这是需要保留的负结果。

| 项 | 旧 v1(#750) | v2(#907) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(整 epoch 累积) | **3 次**(per-batch;全局 batch 4096) |
| 调度器 | `total_steps=EPOCHS*len(loader)`,实际每 epoch 只 step 一次 | 每 batch step;`total_steps=3000`、`warmup_steps=150` |
| lr | 1e-3 | **1e-4**(官方 run.sh) |
| recon weight | 1.0 | **1000.0** |
| quant weight | 1.0 | **0.01**(quant/recon = 1e-5) |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq/`)

1. `config/train_config.json` + `train_config.py`
   - `LR=1e-4`,新增 `RECON_WEIGHT=1000.0`、`QUANT_WEIGHT=0.01`。
   - `BETA=0.25`、batch 4096、1000 epoch、L=3、K=256、AdamW、clip 1.0 保持项目冻结协议。
2. `losses/__init__.py`
   - `TotalLoss` 支持逐项权重:`loss = 1000 * reconstruction + 0.01 * quantization`。
   - `build_loss` 从配置读取 `RECON_WEIGHT`/`QUANT_WEIGHT`,缺省仍为 1.0(v1/探针兼容)。
3. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 执行 `optimizer.step()` 与 `scheduler.step()`;
     `total_steps=EPOCHS*steps_per_epoch`、`warmup_steps=WARMUP_EPOCHS*steps_per_epoch`。
   - 新增 1-epoch scale audit 钩子,记录加权 reconstruction/quantization 两项
     loss 与 `encoder.rq.decoder` 梯度范数占比。
   - `train_start` 记录 step/weight/scheduler 字段;train 行记录 `quant`。
4. `diagnostics.py`:σ²=1.0×Var(Z),逐层 `O_π`/`K_eff`/perplexity/活跃码/三码 collision;
   `O_π` 使用 Poincaré 测地码本距离(硬选码的实际度量)。
5. `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`:真实入口 1 epoch 与
   100 epoch(每 5 epoch 评估),含 checkpoint 重载。

## v2 必填证据

- `adaptation_level = approximate_adaptation`
  - 官方:lr 1e-4、recon 1000、quant 0.01、beta 0.25、AdamW/RiemannianAdam、
    grad clip 1.0、每 batch 一次 step。
  - 项目冻结:batch 4096(official 2048)、1000 epoch(official 5000)、
    MLP 512/256/128、L=3/K=256(official 4/128)、stage1 sentence-T5 embedding、
    50-epoch warmup + 线性衰减。作者脚本未传 weight decay,候选保留项目 1e-4。
  - `parameter_alignment` 含四个核心键 `batch_size`/`lr`/`step_per_epoch`/
    `loss_weights`,逐项给出 paper/candidate 或 reason。
- `scale_audit`:
  - `losses`:reconstruction **0.505416**(加权,raw MSE≈5.05e-4)、quantization
    **2.5666e-05**、total 0.505442。
  - `grad_norm_share`:reconstruction **0.99999987**、quantization **1.961e-05**。
  - quant/recon 标量比 **1e-05** <10,量化梯度占比 <<0.9;仍写
    `normalization_checked=true` + `imbalance_note`(权重/梯度口径核查)。
- `dynamics_sentinel`:100 epoch、每 5 epoch;指标见下表。

## 1-epoch 与 100-epoch 结果

| 指标 | 1 epoch | 100 epoch |
|---|---|---|
| collision(三码) | **0.036384**(9,561/9,922 唯一) | **0.985084**(148/9,922) |
| 活跃码字 | 256 / 256 / 256 | **4 / 10 / 18** |
| perplexity | 213.2 / 162.7 / 166.7 | 2.41 / 5.12 / 7.46 |
| `O_π` | 0.00536 / 0.01721 / 0.04249 | 0.48555 / 0.30221 / 0.24560 |
| `K_eff`(σ²=Var(Z)) | 186.7 / 58.1 / 23.5 | **2.06 / 3.31 / 4.07** |
| checkpoint 重载差异 | 0 / 9,922 | **0 / 9,922** |

趋势:第 5 epoch collision 0.0396,第 20 epoch 0.9586,第 30 epoch 0.9995,
此后缓慢恢复到第 100 epoch 0.9851;三层活跃码降到 4/10/18。
v2 审计输出 `collision > 0.40` 退化 warning;`K_eff` 仍 >1.1,未触发第二类 warning。

## 独立指标

`results/research/issue907/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| Poincaré exp/log、Möbius 加、测地/成对距离 | 3.81e-6(阈值 1e-5) |
| d-HSTE 并行传输梯度 | 0.0 |
| 加权 reconstruction + quantization | 3.84e-5 |
| σ²=Var(Z) | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 官方参数(lr/recon/quant/beta/batch/epochs/K) | 0 |
| 前向/反向有限 | true |

## 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq/tests -q`:**13 passed**。
新增 `test_per_batch_and_audit.py` 覆盖 per-batch、加权 loss/梯度占比、官方参数、
Var(Z) 诊断;原 `test_ghrq.py` 的 HRA/d-HSTE/重载用例继续通过;
`test_chunk_weighting.py` 的标量容差改为相对 1e-6(权重放大 1000× 后的浮点加法)。

## 审计

`audit_ten.py`:

```
ALIGNED (22/22): ... GHRQ-VAE ...
MISALIGNED (0): none
UNVERIFIED (0): none
```

GHRQ-VAE 当前证据 `ALIGNED`,引用 `arXiv:2609.26342v2` + 官方仓库 commit
`58b7d1ca018d97ac7cf75febb8c10c3a4e4cc7aa`;历史 #750 证据保留。
审计对 100-epoch collision 0.985 输出退化 warning。

## 约束

未启动正式 Stage2/Stage3;产物仅在 `results/research/issue907/` 与
`results/research/issue354/mechanism_evidence/TIGER_2018_geohrq_rq/`。
