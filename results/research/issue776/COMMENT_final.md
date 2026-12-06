@cpxjazz123 已完成 DIGER 固定版本的正式 Stage2 与冻结 Stage3，并归档、关闭本 Issue。

- Stage2：`stage2_f26fe808ac8b42ee85cf02e2450f4fb2`，1000 epoch 完成；**发生 L1 坍缩**，占用 10/205/175，三码碰撞 `0.5950413`（>0.4）；按 Issue 要求保留退化指标、不重跑，Stage3 使用既有 waiver。
- Stage2 身份：SID `c98b74b2…`，checkpoint `b8ba67bd…`，sigma 最终 `0.20194006`，重载 `differing_items=0`。
- Stage3（冻结）：generation `Dec-07-2026_00-42-46`，trainer `a0780aa6…`，world 1、batch 4096、infer 512、150 epoch、seed 42、beam 20；`test_R@10=0.0722993703`、`R@5=0.0642257387`、`NDCG@10=0.0606619049`（n=24,772）。
- Stage4：`verdict=PASS`、`archive_ready=true`；decode trace 24,772 行、`rank_mismatches=0`、r10 逐样本复现。
- 归档：`r2:genrec/403/`（51 个文件，含 SID、Stage2 源码、checkpoint、recall、decode trace 与 table）。
- 记录：`results/research/issue776/{REPORT.md,STAGE3.json}`；Stage2 指标 `results/stage2_RQ-VAE/TIGER_2018_diger_rq/stage2_metrics/c98b74b2….json`。

披露：冻结 trainer `a0780aa6` 不写 `archive_binding`/`stage3_checkpoint_sha256`；本次由官方 `stage3_archive_binding` 助手创建 binding，并在运行记录中补上 checkpoint sha；Standalone decode trace 被包装为 Stage4 审计要求的 rank0 shard/manifest。训练与测试数字未改变。
