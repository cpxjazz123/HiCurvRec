# Issue #1018 报告:HyperVQ 全量重跑(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_hypervq_rq`;候选提交 `efdc3d23b1cc`;配置 SHA-256
`964c006e8e850a31ab737ddf1bb88185aef2c2aa7784af7d6e2a5c4d60dbe49a`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2、未写额外审计产物。

## 1. Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_3a7f786aae254a94b275437f1adf187d`;status `completed`,epoch 1000,wall 157.1 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `671bc7866af0f5ac6c33691dd3a35eefdd6acbf025377f3719cc55110bc5aae6`。
- 层占用:**L1 1 / L2 1 / L3 1**;L3 collision `1 - 1/9922 = 0.999899`。
- 训练末值:`raw_unique=1`、collision `0.9998992138681717`、loss `2.0891e-04`、quant `1.1419e-07`。
- 导出:单一代际直接导出,`export_manifest.json`:`differing_items=0`、`original_differing_items=0`、
  `same_l1=same_l3=1.0`、`tokens_match=true`(无 checkpoint 重写差异)。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3:被 MCP 硬门槛拒绝(未启动)
`stage3_start` 返回 `started:false`:

```
SID quality gate: three-level collision 0.999899 is not below 0.40: 100.0% of the items share an SID with another item
```

`sid_quality` 原文:

```json
{"allow": false,
 "reason": "three-level collision 0.999899 is not below 0.40: 100.0% of the items share an SID with another item",
 "collision": 0.9998992138681717,
 "quant_error": null,
 "effective_rank": null,
 "warnings": [],
 "limits": {"collision": 0.4, "quant_error": [0.035, 0.1], "effective_rank": 8.0}}
```

按 Issue 规则**未绕过**门槛,未启动 150 epoch,因此没有新的 `test_R@10`/`R@5`/NDCG。

## 3. 三列对照
| 来源 | test_R@10 | Δ vs 新基线 0.070400 |
|---|---|---|
| legacy HyperVQ | 无(旧 v2 100-epoch collision 0.9976、active `[4,4,7]`,坍缩终止,未跑正式 Stage3) | 不可计算 |
| 新基线 | 0.070400 | 0 |
| 本次重跑 | **无(Stage3 被 SID 门槛拒绝)** | 不可计算 |

结论:HyperVQ 在当前冻结配置下仍坍缩(三码各只剩 1 个码字),无法进入 Stage3;复现结果为“Stage2 完成、Stage3 门槛拒绝”,基线 0.0704 仅作披露。
