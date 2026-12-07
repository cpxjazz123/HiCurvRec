# Issue #874 — R3-VAE v2 paper-path alignment, scale audit and dynamics sentinel

## 结论

R3-VAE 的机制对齐仍为 **ALIGNED**(paper 路径,`genrec.alignment/2`);证
据 = `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/d6dbeb7fd8c2__noconfig__issue874.json`。

按 #874 要求把 v2 的三个缺口补齐并重跑 1-epoch 尺度审计与 100-epoch 动力学哨
兵:**按论文的 per-batch 更新步频 + AdamW lr 5e-4 / wd 1e-5 / λ=0.01 / Top-K=4
仍然严重塌缩**,100 epoch 三码碰撞率 **0.9834**(165 个唯一三码),比 v1 的
0.8729 更差。这是负结果,正式 Stage2/Stage3 均未启动(§19g 明确禁止)。

| 项 | 旧 v1(#722) | v2(#874) |
|---|---|---|
| 每 epoch 更新步数 | 1 次 `optimizer.step()`(全 epoch 累积) | **3 次**(per-batch;全局 batch 4096,单卡 3 个分块) |
| 调度器 | `total_steps=1000`,warmup 50 步 | `total_steps=1000×3=3000`,warmup 150 步 |
| lr | 1e-3 | **5e-4**(论文) |
| weight decay | 1e-4 | **1e-5**(论文) |
| 1-epoch collision(导出 SID) | 0.8729 | **0.4841** |
| 100-epoch collision | 0.8729 | **0.9762**(训练器报告)/ 0.9834(诊断脚本) |
| 100-epoch 每层活跃码字 | 448 起冲突扩展前 256/256/256 | **12 / 20 / 13** |
| `K_eff`(σ²=Var(Z)) | 旧证据未按 Var(Z) 计算 | **4.81 / 5.55 / 3.86** |
| `O_π` | — | **0.208 / 0.180 / 0.259** |
| checkpoint 重载逐商品一致 | 一致 | **9,922/9,922 一致** |

## 代码改动(`stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq/`)

1. `train_rqvae.py`
   - 新增 `train_epoch`:每个 mini-batch 做 `optimizer.step()` + `scheduler.step()`;
     `total_steps = SCHEDULE_EPOCHS * steps_per_epoch`.
   - 新增 `1-epoch scale audit` 钩子(`audit` 参数):按 batch 记录
     `reconstruction` / `metric` 两项的 loss 标量与 `encoder.rq.decoder` 梯度范
     数占比;`metric` 为常数时梯度记为 0。
   - 主循环改为每 epoch 调 `train_epoch`,每个 `EVAL_INTERVAL` 评估;train 行
     每 epoch 记录 `loss/recon/metric/lr`,eval 行额外记录 `collision`。
   - 常量:`LR=5e-4`、`WEIGHT_DECAY=1e-5`、`SCHEDULE_EPOCHS=1000`;
     `BATCH_SIZE_PER_RANK=4096`、`EPOCHS=1000`、`L=3`、`K=256` 保持项目协议。
2. `diagnostics.py`:按 issue 要求用 **σ²=1.0×Var(Z)** 计算每层
   `O_π`、`K_eff`、perplexity、活跃码字,以及三码 collision;`O_π` 用欧氏
   码字距离(论文 Eq.(1) 定义),R3 自身的评分码本与 Top-K 混合不影响该诊断
   口径。
3. `scripts/scale_audit_1epoch.py`:真实入口 1 epoch,输出
   `results/research/issue874/scale_audit.json`;含 loss 比、梯度占比、
   checkpoint 重载一致性。
4. `scripts/sentinel_dynamics.py`:真实入口 100 epoch、每 5 epoch 评估,输出
   `results/research/issue874/dynamics_sentinel.json` 与 `sentinel/reload.json`。

## v2 必填证据

- `adaptation_level = approximate_adaptation`;论文公开 lr 5e-4 / wd 1e-5 /
  λ 0.01 / L=3 / K=256;未公开 batch、scheduler、warmup、PD 的 preference
  vector p;候选以输入商品 embedding 作 p,参考向量在 32-d tokenizer latent
  中做投影(`r3.py` 的维度适配)。batch 4096、warmup 50 epoch + 线性衰减、
  clip 1.0、Top-K=4 保留项目/仓库协议。
- `parameter_alignment` 四个必填键:`batch_size`、`lr`、`step_per_epoch`、
  `loss_weights`(每项含 `paper`/`candidate`),另有 wd/optimizer/top_k/
  codebook_size/levels。
- `scale_audit`:
  - `losses`:reconstruction **0.38465**、metric **−0.014077**
    (λ·L_metric,λ=0.01;L_metric=−SC+PD);total 0.370574。
  - `grad_norm_share`:reconstruction **0.9286**、metric **0.3737**。
  - 主项存在,标量比值 |metric|/recon = 0.0366 < 10,metric 梯度占比
    0.374 < 0.9,故无需失衡豁免;仍写 `normalization_checked=true` +
    `imbalance_note`(说明输入/MSE 口径与论文对比)。
- `dynamics_sentinel`:100 epoch、每 5 epoch,指标见上表;审计输出
  `collision > 0.40` 退化 warning。

## 独立指标(全部 0 误差)

`results/research/issue874/alignment_metrics.py`:

| 核对项 | 误差 |
|---|---|
| 参考投影 α=⟨z,r⟩/‖r‖²、e0=z−αr | 0.0 |
| 归一化点积 softmax 评分 | 0.0 |
| Top-K=4 原权重混合码字 | 0.0 |
| SC/PD 公式 | 0.0 |
| 逐商品平方 L2 重建 | 0.0 |
| σ²=Var(Z) | 0.0 |
| 每 epoch optimizer/scheduler 步数(3/3) | 0 |
| 论文参数(lr/wd/λ/Top-K/batch/epochs/码本) | 0 |
| checkpoint 重载 SID 差异 | 0/9,922 |

## 测试

`stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq/tests`: **32 passed**。
新增 `test_per_batch_and_audit.py` 覆盖:每 batch 更新、两项 loss/梯度占比、
论文参数常量、σ²=Var(Z) 与 per-level 诊断;原有 `test_r3_chunk_weighting.py`
继续通过。

## 审计

`.agent/skills/ten-mechanism-repro/scripts/audit_ten.py`:

```
ALIGNED (21/21): ... R3-VAE ... 
MISALIGNED (0): none
UNVERIFIED (0): none
warnings: dynamics_sentinel collision 0.983 > 0.40: ... codebook degeneration risk
```

R3-VAE 当前证据 `ALIGNED`,引用 `arXiv:2604.11440v3` + `md/07_R3-VAE.md`
+ `SOURCES.md`;历史 `#660/#717/#718/#720/#721/#722` 证据保留。

## 风险

per-batch 更新 + 论文学习率没有解决 R3 的三码塌缩,反而在 100 epoch 时把
每层活跃码字压到 12/20/13。K_eff 仍 >1.1,未触发 v2 的第二条 warning,但
`collision 0.983` 已触发退化 warning;若未来只用于诊断可继续排查参考向量
尺度/SC-PD 权重,但按 §19g 不得用调参后的同机制再跑正式训练。
