# Issue #936 — GRIT-VQ v2 原地重对齐（TIGER_2018_grit3_rq）

## 结论

完成 v2 原地重对齐与机制证据；**短程哨兵仍触发 collision 警告**，按 Issue
「失败也须记录并关闭」条款如实归档，**未启动正式 1000-epoch Stage2 或 Stage3**。

- 机制行为：`genrec.alignment/2` 判 **ALIGNED**（22/22 全仓，0 MISALIGNED / 0 UNVERIFIED）。
- 哨兵：`collision=0.6035 > 0.40`，审计输出退化风险 warning；
  `K_eff=6.58/14.57/21.87` 全部 > 1.1，`active_codes=100/197/245`，
  checkpoint 重载 `0/9,922`。即：**低秩码本未塌缩，但三码仍高度冲突**，
  未达到正式全链准入；100-epoch 内 collision 从 0.98 降到 0.60，仍在改善。

## 改动

| 项 | 旧 | 新 |
|---|---|---|
| 更新步频 | 整 epoch 累积，1 次 step/epoch | **每 mini-batch 1 次 step**；3 steps/epoch，total 3000，warmup 150 |
| 优化器 | AdamW，共享 lr=1e-3 | **Adam 分组**：M(`mix_a/mix_b`)=1e-3，W(`transform.weight`)=2e-3，E/encoder/decoder=5e-4，wd=1e-4 |
| 谱裁剪 | `spectral_bound=1.0` | **2.0**（论文 τ_W∈[1.5,2.0]） |
| W 初始化 | 被通用 Xavier 覆盖 | **保留 GritVQLayer 的 identity 初始化** |
| 重建损失 | 坐标平均 MSE（比潜空间量化小 768×） | **逐商品坐标平方 L2（Eq. 5a）** |
| 联合训练保障 | 无 | **Protocol 10.2**：usage floor `λ_u=5e-4, τ_u=1/K` + 每步 dead-code reset |

保持：`z_q` 前向严格等于硬选码、半径 `r=δ^0.5` 梯度、`M E W` 低秩混合 +
行归一化 + 谱裁剪、`rank=8`、硬 NN 检索与导出选码一致。

## 1-epoch scale audit

| 项 | 值 |
|---|---|
| reconstruction | 0.760911 |
| quantization | 0.023707 |
| grad share: reconstruction / quantization | 1.0001 / 0.0041 |
| steps/epoch | 3 |
| 1-epoch raw collision | 0.966741 |
| reload differing | 0 |

`normalization_checked=true`：重建改为逐商品平方 L2 后标量尺度与 Eq. (5a)
一致；quantization 是主项而非辅助项，辅助项 >0.9 规则不适用。

## 100-epoch dynamics sentinel（真实 1000-epoch 调度，`σ²=Var(Z)`）

| 项 | L0 | L1 | L2 |
|---|---|---|---|
| active codes | 100 | 197 | 245 |
| perplexity | 63.4 | 80.0 | 154.2 |
| O_pi | 0.152 | 0.069 | 0.046 |
| K_eff | 6.58 | 14.57 | 21.87 |

- 三码 raw collision：epoch 5 **0.980** → epoch 50 **0.723** → epoch 100 **0.6035**。
- 导出扩展后 unique=9,922/9,922；checkpoint 重载 `differing_items=0`。
- 训练损失（epoch 100）：recon 0.1257、quant 0.0206；lr≈9.47e-4。

**风险结论**：`K_eff` 健康、活跃码数正常，但三码 collision 仍 >0.40。
按 v2 审计规则这是正式全链前的退化风险 warning；Issue #936 未授权正式
Stage2/Stage3，因此不继续运行，也不以调参掩盖。若后续要正式复现 GRIT-VQ，
必须先在同一固定 ARM 内继续定位三码冲突（rank=8 与 batch 4096 的口径差异、
低秩混合对 256 码方向的分辨率），再重跑哨兵。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/tests -q`：**17 passed**
  （新增 per-batch、Adam 分组、identity 初始化、Eq. 5a 重建、usage floor 用例；
  删除已失效的 chunk-share 用例）。
- `audit_ten.py`：GRIT `ALIGNED`，全仓 **ALIGNED 22/22**；
  唯一 warning 为本 Issue 的 sentinel collision 0.604 > 0.40。
- 未调参、未换 seed、未重跑；未启动正式 Stage2/Stage3。

## 文件

- `stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/{train_rqvae.py,train_config.py,config/train_config.json}`
- `stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/model/{layers.py,model.py}`
- `stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/losses/reconstruction.py`
- `stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/tests/{test_v2_per_batch.py,test_grit.py,test_grit_issue731.py}`
- `results/research/issue936/{scale_audit,sentinel}.py` 与两个 JSON
