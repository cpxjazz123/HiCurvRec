## Issue #1205 结果摘要

已完成并推送 Issue #1205 的冻结方案分析（交付提交 `6d23c2baa01f32bcefce22d56dc9691cb06f3376`）。

- **输入对齐**：24,772 测试事件、七组 per-sample Top-10 hit NPZ 的 `global_row`/`target_item` 与 `test.parquet` 逐行一致；命中总数 `tiger=2345, full_graph=2469, p4=2558, k13=2205, c4=2450, uniform_fusion=2459, task_fusion=2579`，逐项等于官方 `rq2_full_results.json`（formal + diagnostic）。无重复购买事件；训练未见有向转移对 21,821 (88.09%)、无向共购对 17,403 (70.25%)。
- **任务一（表 1）**：8 特征共 40 个非空关系组 + Overall 全部输出；所有组覆盖 24,772 事件；最小 n=176、最小目标数=93；低支持组=0。阈值只来自训练集（`train.parquet` 131,837 个 `(history[-1], target)` 对）；精确零值对所有连续特征统一独立成组（审计修正 `copurchase_lift` 后 `zero=17,403`）。完整分组表见 `results/research/rq2_relation_feature_interaction/REPORT_RQ2_RELATION_FEATURE_INTERACTION.md` 表 1，完整差值/discordant 计数见 `SUPPLEMENT_TABLES.md` 表 S1/S2。
- **任务二（表 2A）**：24 个「8 特征 × 3 单模体对」整体交互检验（`target_item` 聚类稳健 Wald，1000 次目标聚类 bootstrap 95% CI，Holm family=24）中 **6 个 Holm 显著**：
  - `copurchase_lift` P4−K1,3：range 4.87pp，95% CI [2.70, 7.69]，raw p=0.00027, Holm=0.0057
  - `copurchase_lift` K1,3−C4：range 4.92pp，CI [3.22, 7.53]，raw p=4.25e-5, Holm=0.00098
  - `neighbor_jaccard` P4−K1,3：range 3.46pp，CI [2.14, 5.19]，raw p=4.10e-5, Holm=0.00098
  - `next_dist_similarity` P4−K1,3：range 2.54pp，CI [1.82, 4.33]，raw p=0.00094, Holm=0.0178
  - `next_dist_similarity` K1,3−C4：range 1.97pp，CI [1.21, 3.50]，raw p=0.00012, Holm=0.0027
  - `transition_directionality` P4−K1,3：range 4.25pp，CI [3.15, 8.85]，raw p=0.00055, Holm=0.0110
  - P4−C4 全部 8 个特征均无 Holm 显著项。
- **任务三（表 2B）**：固定目标商品 B 的目标内 FE/去均值检验（控制来源商品流行度、历史长度、来源训练转移支持度，24 项 Holm）中 **3 个 Holm 显著**：
  - `brand_same` P4−K1,3：+3.176pp same-vs-different，Holm=0.0088，但可识别事件覆盖率仅 33.3%（8,238 事件/905 目标；主分析 Holm=0.781，仅作有限证据）
  - `copurchase_lift` P4−K1,3：+1.113pp/1SD，Holm=0.0027，覆盖率 60.1%（14,895 事件/1,881 目标）
  - `copurchase_lift` K1,3−C4：−1.043pp/1SD，Holm=0.0014，覆盖率 60.1%（14,895 事件/1,881 目标）
- **结论**：同时通过主分析与固定目标检验的稳健关系交互仅有 **`copurchase_lift` 的 P4−K1,3 和 K1,3−C4**；其余主显著特征（neighbor Jaccard、next-distance、transition directionality）在固定目标控制后不显著或仅方向性一致；`brand_same` 覆盖有限；P4−C4 无稳健关系交互。不声称所有关系特征下模体都发生偏好互换，不把案例等同于真实购买动机标注。完整统计 JSON、案例（26 事件，固定抽样规则）、SVG 图、补充表与复现命令见下。
- **验证**：TDD 合约测试 red→green，最终 `8 passed in 1.40s`；正式分析 exit 0（24.6s）；报告渲染 exit 0；从原始 NPZ/parquet 独立重算全部 40 组、24 主交互、24 固定目标斜率通过（`results/research/issue1205/INDEPENDENT_VERIFICATION.json` 中 `all_passed=true`）；SVG XML 校验通过；公共 Infra 哈希前后无差异（`INFRA_DIFF.txt` 为空）。
- **交付物**：
  - `results/research/rq2_relation_feature_interaction/REPORT_RQ2_RELATION_FEATURE_INTERACTION.md`
  - `results/research/rq2_relation_feature_interaction/SUPPLEMENT_TABLES.md`
  - `results/research/rq2_relation_feature_interaction/{results.json,thresholds.json,alignment_audit.json,feature_audit.json,cases.json,figure_data.json,figure_motif_relative_to_fullgraph.svg}`
  - `results/research/issue1205/{CONTRACT.md,DIAGNOSIS.md,HYPOTHESES.json,RUN_LOG.md,CHECK_1205.md,VERDICT.md,PROGRESS.json,INDEPENDENT_VERIFICATION.json,COMMENT_RESULT.md}`
  - 实现与测试：`tools/research/rq2_relation_feature_interaction.py`、`tools/research/rq2_relation_feature_interaction_report.py`、`tools/research/tests/test_rq2_relation_feature_interaction.py`
- 说明：初版零值规则合同审计修正（无条件隔离精确零值组，阈值不变）已透明记录在 `RUN_LOG.md`、`CHECK_1205.md`、`VERDICT.md`；所有最终数字来自修正后重跑。既有 Instruments 测试集已用于探索，本分析为探索性机制分析，尚无独立未使用数据集复核。
