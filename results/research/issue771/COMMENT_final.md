@cpxjazz123 已完成 SimRQ (SimVQ) 固定版本的完整 Stage2 + Stage3；未改代码/配置，未因指标重跑。

- Stage2：`stage2_2a9cf964c9ec4e8cab4da18d2de34f0a`，1000 epoch 完成；SID `f7ad5422…`，checkpoint `7246270d…`。
- **SID 坍缩（如实记录）**：collision `0.9808506349526305`，L1/L2/L3 占用 `1/1/190`；Stage3 按 Issue 授权使用 waiver，并标明为越闸测量。
- 导出：live 与 checkpoint 重导出差 44 项；框架用 checkpoint 重写 canonical SID，重写后 `differing_items=0`、`same_l1/same_l3=1.0`。
- Stage3：`Dec-06-2026_23-10-52`，固定 trainer `a0780aa6…`、单卡 batch 4096、150 epoch、seed 42、beam 20。
- 结果：**test R@10 = 0.08041336993379622**，R@5 = `0.06991764895850153`，NDCG@10 = `0.06480405788895284`；超过 `0.065` 线。
- Stage4：`single-gpu` **PASS**，`archive_ready=true`；报告 `results/research/stage4/audits/audit_20261206T123535Z.json`。
- 归档：`r2:genrec/401/`，六件套齐全；decode trace 24,772 行、rank mismatch 0。

报告：`results/research/issue771/REPORT.md`。关闭本 Issue。
