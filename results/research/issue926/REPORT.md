# Issue #926 — CoST v2 完整 Stage2 / Stage3（level-0 模型级修复）

## 结论

CoST(`TIGER_2018_cost3_rq`)在 Issue #926 的固定 ARM 上完成最终一次 1000-epoch
Stage2 与 150-epoch Stage3；raw level-0 占用已不再坍缩。Stage4 **PASS**，
六件套归档到 **`r2:genrec/451/`**。

| 指标 | 值 |
|---|---|
| Stage2 run | `stage2_81b0749095da45c79eb15700095ccfee` |
| Stage2 预算 | 1000 epoch，单卡 global batch 4096，seed 42，275.7 s |
| 导出 SID SHA | `71a17a741545a1e18412526ffc6694569eb48a3964498e8c2c817707c8b56da4` |
| SID 宽度 | **4**（唯一三码 + 常量计数器 192） |
| Stage2 L3 collision | **0.0** |
| **raw L0 占用** | **64 / 64**（epoch≥200 全程 64） |
| raw L1 / L2 占用 | **64 / 58–62** |
| raw L0 perplexity / K_eff | **62.50 / 61.41** |
| checkpoint 重载 | **0 / 9,922** |
| `test_R@10` | **0.092080** |
| `test_R@5` | 0.076942 |
| `NDCG@5` / `NDCG@10` | 0.067654 / 0.072520 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/451/`**，56 files |

`R@10 = 0.092080 > 0.065`，与 v1 的 0.0922 基本持平；差异主要来自冲突解析从
“最小代价”改为“首个空闲 (q1,q2)”以及新增的 usage regularizer。

## 模型级修复（Issue #926 要求）

此前只修分配层，raw L0 仍只有 4/64。最终修复提交 `03abb8a65b`：

- 在训练损失中加入 **`0.1 × (−H(mean soft L0 assignment))`**：用当前 batch 的
  latent 方差作核宽，softmax 距离得到每个商品对共享表的软分配，再对平均
  usage 做负熵惩罚。权重 0.1 复用论文的 `alpha`，没有另外调参。
- 该正则作用于 encoder 与共享表，不重置任何行；50-epoch 对照中 loss 稳定
  (~0.5)，quantisation ~0.11，raw L0 64/64、L1 54、L2 28。
- 删除并否决了之前的 k-means/死行重置：它们会把 latent 尺度的行注入共享表，
  使 quant loss 发散到 5.5e3–5.8e5。

## raw 与分配两套占用（最终）

| level | raw 选码 | raw perplexity | raw K_eff | 导出分配 |
|---|---|---|---|---|
| L0 | **64 / 64** | **62.497** | **61.405** | 64 / 64 |
| L1 | **64 / 64** | **50.417** | **42.776** | 64 / 64 |
| L2 | **61 / 64** | **16.868** | **11.457** | 64 / 64 |

epoch ≥ 200 的 raw 趋势（每 100 epoch）：

| epoch | raw L0 | raw L1 | raw L2 |
|---|---|---|---|
| 200 | 64 | 64 | 58 |
| 300 | 64 | 64 | 62 |
| 400 | 64 | 64 | 60 |
| 500 | 64 | 64 | 60 |
| 600 | 64 | 64 | 60 |
| 700 | 64 | 64 | 61 |
| 800 | 64 | 64 | 62 |
| 900 | 64 | 64 | 61 |
| 1000 | 64 | 64 | 61 |

raw 三码表仍有 5,066 个不同三码（未去重），导出时的唯一三码分配负责补齐
到 9,922；这不再掩盖 raw L0 占用。

## 固定版本

- 最终 Stage2 源码提交：`03abb8a65be09116bb695a80aad442a9669ba7b7`
- 配置 SHA：`74e8de6146ca7ceac093280a9a4fab21012258dd11a73312068309db1254dc7b`
- v2 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_cost3_rq/alignment/03abb8a65be0__74e8de6146ca__issue926.json`（`ALIGNED`）
- 论文口径：Adam、lr 1e-4、K=64×3、dim=96、β=0.25、τ=0.1、α=0.1、
  `L_mse + 2 L_rq + 0.1 L_cl`，外加上述 anti-collapse 正则（adaptation 记录）。

## Stage3 / Stage4 / R2

- generation：`results/stage3_T5Train/TIGER_2018_cost3_rq/logs/Amazon_2018_Instruments/Dec-08-2026_21-00-24`
- single-gpu：`batch=1024`、infer 512、global 1024（参考 4096 为四卡口径，
  已如实记录）
- trainer SHA `83618216…`，checkpoint SHA `c5b8d9d9…`
- Stage3 同轮写出 `decode_trace.npz`、shards/manifest 与派生表
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0，archive_ready
- R2 `451`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`
- 台账：`results/research/issue139/r2_ledger.json` 键 `451`

## 验证

- `pytest .../TIGER_2018_cost3_rq/tests -q`：**19 passed**
- `audit_ten.py`：CoST `ALIGNED`，最终证据 `03abb8a65be0__74e8de6146ca__issue926.json`
- Stage4：PASS
- 未使用多种子；未按指标选择重跑；最终这次 1000-epoch Stage2/150-epoch Stage3
  为修正机制后的唯一有效运行
