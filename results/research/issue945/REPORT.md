# Issue #945 — Guided SID v2 单次完整 Stage2 / Stage3 实跑

## 结论

完成 Guided SID v2 单次 1000-epoch Stage2 与 150-epoch Stage3；Stage4
**PASS**，六件套归档 **`r2:genrec/464/`**。`test_R@10 = 0.070442 > 0.065`。
100-epoch 哨兵的细层坍缩在正式训练后段恢复：guided 层保持 100% 强制，
自由层 active codes 最终为 **256/133/189**，三码 collision **0.122455**。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_4e464a7934b94018abd7a69fde5e16f6` |
| Stage2 预算 | 1000 epoch，单卡 global 4096，seed 42，127.1 s |
| SID SHA | `ddae76eecf344ca73200d8ef9fb5e59e44dcbb356e552b7ad77288c30880447f` |
| Stage3 generation | `Dec-09-2026_02-34-18` |
| `test_R@10` | **0.070442** |
| `test_R@5` | 0.058251 |
| `NDCG@5` / `NDCG@10` | 0.049955 / 0.053861 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/464/`**，57 files |

## 导出修复（保持 guided 强制索引）

Stage2 首次导出后，`tools/research/stage2/export_check.py` 在复检时**没有传
`first_codes`**，把 trainer 的 guided 表误判为不一致并用无 guided 的 checkpoint
表重写（manifest `original_differing_items=4647`），这会静默破坏机制。
最小修复：`export_check` 检测 `get_indices` 的 `first_codes` 参数并从
`results/research/issue354/guided_sid_buckets.npz` 传入 buckets；随后用
run snapshot 重新生成 manifest。恢复后的 SID 重载 **0/9922** 差异，
manifest `tokens_match=true`、`same_l1=1.0`，Stage3 入场通过。

## Stage2 实测

| 项 | 值 |
|---|---|
| guided 层 | level 0 强制属性桶索引，100% |
| final raw collision | **0.122455**（8707/9922 unique） |
| raw / export occupancy | **[256, 133, 189] / [256, 133, 189]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 10.020971 |
| L1 positive hit / negative hit | 0.116381 / 0.011614 |
| L3 refinement gain | 1.180601 bits |

epoch ≥ 200 的 collision（每 100 epoch）：

| epoch | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| collision | .3921 | .2412 | .1733 | .1508 | .1376 | .1273 | .1223 | .1216 | .1225 |

## Stage3 实测

- 150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- 入场诊断：`collision=0.1225` 通过 0.40；`quant_error=1.093`、
  `effective_rank=18.98` 仅告警。
- checkpoint SHA `e3e3e16d…`，trainer SHA `83618216…`。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `464`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与口径差异

- 100-epoch 哨兵的细层坍缩（active [256,8,10]、K_eff≈1.04）在正式
  1000 epoch 后恢复到 [256,133,189]，但仍未用满自由层码本；按 Issue
  要求只记录，不调参、不重跑。
- guided 层 100% 强制、level 0 属性桶索引保持不变；Stage3 单卡 batch
  1024 偏差按冻结协议保留。
- v1 Guided `test_R@10=0.07367`；v2 本次 0.070442，差异只作实验记录。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq/tests -q`：**29 passed**
- `audit_ten.py`：Guided `ALIGNED`，全仓 22/22
- Stage4：PASS
- 未调参、未换 seed、未重跑
