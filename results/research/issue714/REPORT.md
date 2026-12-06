# Issue #714 - DRQ 对齐版完整 Stage2 与 Stage3

## 结论

固定候选 `38a04b05b4a6`（trainer SHA-256 `c331d28e…`）完成一次 1000 epoch 单卡 Stage2，并使用**完整快照 `9956a50d`** 的冻结 Stage3 完成一次 150 epoch 正式运行。Stage3 `test_R@10 = 0.081705`，高于 0.065 采纳线，低于冻结基线 `0.1036`。

## Stage2

| 项 | 值 |
|---|---|
| run ID | `stage2_2b076ac083b941cb9c31e6a1a3baa3fa` |
| 源码提交 / trainer SHA | `38a04b05b4a6` / `c331d28e48181f4b…` |
| 配置 | 2018 Instruments，Sentence-T5，单卡 CUDA，global batch 4096，1000 epoch，seed 42，三层 256，潜维 32，λ=0 |
| checkpoint | `6cc745bbdbc7b84f…` |
| SID JSON | `e0841cc277b5890f…`，9,922×4，扩展后 9,922 唯一 |
| 三码 | 9,024 个不同三元组，collision **0.090506** |
| 逐层占用 | **256 / 256 / 256** |
| 重载一致性 | `tokens_match=true`，`same_l1=same_l3=1.0`，0 差异 |
| SID 闸门 | ALLOW；quant error 0.0792，effective rank 4.764，无告警 |

Stage2 产物：`results/stage2_RQ-VAE/_runs/stage2_2b076ac083b941cb9c31e6a1a3baa3fa/TIGER_2018_drqk_rq/result/`。分层指标记录写在 `results/stage2_RQ-VAE/TIGER_2018_drqk_rq/stage2_metrics/e0841ccd….json`。

## Stage3

| 项 | 值 |
|---|---|
| 快照 | `9956a50d6d8dc8f9af4ec979250c6e892f02f33e` |
| trainer / beam SHA | `a0780aa6…` / `22632b0c…` |
| generation | `Dec-06-2026_11-08-21` |
| 协议 | world_size 1，train 4096，infer 512，150 epoch，seed 42，beam 20，NO_EVAL=True，BF16，compile |
| 输入 SID | `e0841cc2…`，与 Stage2 同一份 |
| test n | **24,772** |
| R@5 / R@10 | **0.067899 / 0.081705** |
| NDCG@5 / NDCG@10 | **0.058822 / 0.063277** |
| 采纳 | **通过** 0.065；低于基线 0.1036 |

Stage3 使用 `results/research/issue695/snapshot/stage3_T5Train` 中已物化并逐文件校验的 `9956a50d` 快照；运行入口 `results/research/issue714/run_stage3_frozen.py` 在导入前校验 trainer 与 beam 的 SHA-256，不修改快照源码。产物在 `results/stage3_T5Train/TIGER_2018_drqk_rq/logs/Amazon_2018_Instruments/Dec-06-2026_11-08-21/`。只读 `decode_trace` 重放 24,772 行，`rank_mismatches=0`，R@10 与归档一致。

## 证据与边界

- 完整记录：`STAGE2_RECORD.json`、`STAGE3_RECORD.json`；Stage3 产物哈希见后者。
- 仅执行一次正式 Stage2 与一次正式 Stage3；无调参、无多种子、无重复训练。
- 未修改冻结 Stage3 快照；当前 `stage3_T5Train` HEAD 比快照新，因此未直接使用 HEAD 训练器。
- Stage2 首轮导出与 checkpoint 有 2 项碰撞序号差异；框架已按同一 checkpoint 重写 JSON（0 差异），Stage3 使用重写后的、可重载复现的 SID。
