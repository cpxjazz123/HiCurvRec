@cpxjazz123 已完成 SDQ-VAE 固定版本的完整 Stage2 + Stage3，未修改代码/配置，未因指标重跑。

- Stage2：`stage2_1f48798e87bc4c03b6199f6306a96e51`，1000 epoch 完成。
- SID SHA-256：`eaf6b70f6b6eb538bf7162120b6b2b38ca790718c6cfd586cfdbd4aff0ecc0fd`；checkpoint `49dae8b6…`。
- SID 质量：trainer raw collision `0.537694`，Stage2 三码 collision `0.538601`，高于 `0.4` 准入线；Stage3 按 Issue 授权使用 waiver，并如实标记为越闸测量。
- 导出说明：live 导出与 checkpoint 重导出有 2,581 个差异；框架 export check 已用 checkpoint 重写 canonical SID，重写后 `differing_items=0`、`same_l1/same_l3=1.0`。
- Stage3：`Dec-06-2026_22-21-32`，trainer `a0780aa6…`，`world_size=1`、batch 4096、150 epoch、seed 42、beam 20。
- 结果：**test R@10 = 0.07706281285322138**，R@5 = `0.06555788793799451`，NDCG@10 = `0.06181725698427512`；超过当前 `0.065` 线。
- Stage4：`single-gpu` **PASS**，`archive_ready=true`；报告 `results/research/stage4/audits/audit_20261206T114552Z.json`。
- 归档：`r2:genrec/398/`，六件套齐全；decode trace 24,772 行、rank mismatch 0。

报告：`results/research/issue764/REPORT.md`。关闭本 Issue。
