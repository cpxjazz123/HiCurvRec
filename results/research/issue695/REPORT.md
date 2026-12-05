# Issue #695 — QuaSID 指定快照 Stage3 测试补齐

## 结论

使用完整快照 `9956a50d6d8dc8f9af4ec979250c6e892f02f33e` 的 Stage3 代码，对 #694 已完成的 150 epoch checkpoint 做了一次只读正式测试；未重训、未更新 checkpoint、未改 SID。

- 源 Stage2：`stage2_f70ca377edd8424499b9ff5b2bfe5e57`，SID SHA-256 `b710becdd84b49430e21eb2f468ac58c13f38d58ac81f89bf0a7e9560afe2fe3`。
- 源 Stage3 训练 generation：`Dec-06-2026_06-58-13`，checkpoint SHA-256 `9b2efcbd8236ea09aa8b82d99ff38e9a68a46c396b0762a705943083f9dc73a2`。
- 快照：`9956a50d6d8dc8f9af4ec979250c6e892f02f33e`；导入前校验 trainer SHA-256 `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`、`sid_beam_search.py` SHA-256 `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6`。
- 新评估 run ID / generation：`Dec-06-2026_07-32-13`；single-gpu，world_size=1，infer batch 512，beam 20，seed 42；训练配置保持 `batch_size=4096`、`num_epochs=150`（仅评估，不训练）。

## 测试结果

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| Recall@5 | 0.0789197481026966 |
| Recall@10 | **0.09619731955433554** |
| NDCG@5 | 0.06794366844781127 |
| NDCG@10 | 0.07351080225880849 |

与 #694 的 `06223995` 快照结果逐项相同；说明两快照的差异（`sid_beam_search.py` / `trace_identity.py`）未改变本次测试指标。只读评估顺序仍为同 SID、同 checkpoint、同一冻结 Amazon-2018 Instruments 测试集。

## 证据

- 评估结果：`results/stage3_T5Train/TIGER_2018_quasid2_rq/logs/Amazon_2018_Instruments/Dec-06-2026_07-32-13/test_final.json`
  SHA-256 `d7b21ab5e13625314a8d4b9f635056fa8a3ebf66a4704ae83428071fc1561450`
- 单行评估记录：同目录 `test_eval_metrics.jsonl`，SHA-256 `aeb6b82d107e003510c861c917618a83b1a25c96caa2aef00da83c315d777ce2`
- 日志/预测：同目录 `HG_Rec.log`、`predictions/rank0.jsonl`（24 MB）
- 快照文件：`results/research/issue695/snapshot/stage3_T5Train/train_HG-Rec.py` 与 `sid_beam_search.py`（由 `git archive 9956a50d stage3_T5Train` 物化；对应哈希见上）
- 评估脚本：`results/research/issue695/test_only_eval.py`

未启动任何训练；checkpoint 与 SID 均保持 #694 原值。
