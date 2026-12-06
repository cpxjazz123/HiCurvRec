@cpxjazz123 已完成固定版本 GHRQ-VAE 的完整 Stage2 + Stage3；未改代码/配置，未因指标重跑。

- Stage2：`stage2_4ae5c8c537cf4395b7806d76ef6e5c49`，1000 epoch 完成；SID `71c40bbc…`，checkpoint `79ad63d6…`，导出重载 `differing_items=0`。
- **Stage2 SID 坍缩（如实记录）**：L3 collision `0.999596855472687`，L2/L3 各仅 1 个码字，L1 仅 4 个；4 级扩展后导出仍有 9,922 个唯一 SID，但语义层已坍缩。
- Stage3：按 Issue 固定 trainer `a0780aa6…`、`world_size=1`、batch 4096、150 epoch、seed 42、beam 20；因碰撞率越线使用 waiver，并标明为越闸测量。
- 结果：test R@10 **0.05191345067011142**，R@5 `0.04085257548845471`，NDCG@10 `0.037750030843513256`；低于 `0.065` 线，按实际结果记录。
- Stage4：`single-gpu` **PASS**，`archive_ready=true`，0 issues；报告 `results/research/stage4/audits/audit_20261206T094512Z.json`。
- 归档：`r2:genrec/393/`，六件套齐全；decode trace 24,772 行、rank mismatch 0。
- 说明：1024-batch 的旧代际未用于结论；本结果严格来自 Issue 指定的 `a078` trainer 4096-batch 运行。

报告：`results/research/issue752/REPORT.md`。关闭本 Issue。
