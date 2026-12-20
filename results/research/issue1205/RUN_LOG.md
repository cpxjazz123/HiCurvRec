# Issue #1205 RUN_LOG

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/1205
- Start state: `OPEN`
- `INFRA_MODE = FROZEN` — Issue 未授权新建/修复公共 Infra；只新增分析脚本、机制专属合约测试、研究输出与证据文件，不改 `tools/stage2_runtime/`、`tools/mcp_shared/`、Stage3 入口、资产与公共准入规则。
- 本 Issue 为分析型机制分析：不重新训练 RQ-VAE/T5，不调用 LLM；复用既有七组正式 per-sample Top-10 hit NPZ。训练步骤不适用（Issue 原文："不重新训练 RQ-VAE/T5，不调用 LLM"；"这个实验不需要重新训练推荐模型"）。
- 先冻结 `CONTRACT.md` 与 `DIAGNOSIS.md`，再实现/运行分组与交互分析；不读取新分组结果后调整阈值或特征选择。

## 验收清单（最终）

- [x] C1 输入对齐与官方命中数守恒：七个 NPZ 的 global_row/target_item/hit_top10 逐行一致，总体命中数与 `rq2_full_results.json` 一致，记录 SHA-256。
- [x] C2 任务一完整分层：8 特征按训练固定阈值/类别分组，40 个非空组+Overall 的样本数与七模型 Recall@10，以及单模体相对完整共购图差值；阈值无测试信息。
- [x] C3 任务二全局交互：8 特征×3 单模体对整体检验、效应量、95% CI、raw p、Holm p、discordant hit 计数；6/24 Holm 显著；低支持组 0、n 记录完整。
- [x] C4 任务三固定目标分析：目标固定效应/去均值、来源流行度/历史长度/训练支持控制、覆盖率/可识别目标数、固定目标斜率与校正 p；3/24 Holm 显著；仅 copurchase_lift 两对同时通过主+固定目标。
- [x] C5 报告与图：表 1 完整分组、表 2A/2B 主/固定目标交互结果、表后紧跟分析、相对完整共购图差值 CI 图（组大小可见、百分点标注）、补充统计 JSON 与案例规则；`REPORT_RQ2_RELATION_FEATURE_INTERACTION.md`、`SUPPLEMENT_TABLES.md`、`figure_motif_relative_to_fullgraph.svg`、`cases.json` 等生成并校验。
- [x] C6 合约测试：TDD 红→绿（最终 `8 passed in 1.40s`），含输入对齐、无测试泄漏阈值、覆盖/命中守恒、配对差、共同难度 vs 相对优势合成对照、固定目标 FE 正确性；独立原始产物复核 `INDEPENDENT_VERIFICATION.json` 全部通过。
- [x] C7 证据与交付：脚本/测试/报告/JSON/图已提交 `6d23c2baa01f32bcefce22d56dc9691cb06f3376` 并推送；公共 Infra SHA 前后一致（`INFRA_DIFF.txt` 为空）；Issue 评论与关闭见 `COMMENT_RESULT.md` / GitHub issue #1205。

## 时间线

- 2026-12-20：读取 Issue #1205；确认 `INFRA_MODE=FROZEN`；写入冻结合同、诊断与假设注册表。
- 2026-12-20：写 TDD 合约测试（red 收集失败）并实现 `tools/research/rq2_relation_feature_interaction.py`；修复测试/实现后 `8 passed`；提交冻结合同与测试实现（`699e3ecd34543e2a97b4e5751e2292f705f24be9`）并推送；Issue 评论启动执行。
- 2026-12-21 审计修正：初版合同把“零值单独成组”误写成“仅当训练集有零值才建 zero 组”，导致训练集无零值但测试集大量零值的 `copurchase_lift`（测试 17,403/24,772 个零值）被并入 Q1，不符合 Issue 原文“大量相同值尤其为零时独立划出零值组”。按 Issue 原文无条件固定精确零值组（阈值仍只用训练集非零值，且对所有连续特征统一执行），修正合同、实现与合约测试后重跑正式分析；此前一次 26.1s 运行不进入最终结论。修正后测试 `8 passed in 1.40s`。
- 2026-12-20T13:10:38Z–13:11:05Z（UTC）：正式最终分析运行 exit 0，耗时 24.6s；生成 `results.json`、`thresholds.json`、`alignment_audit.json`、`feature_audit.json`、`cases.json`、`figure_data.json`、`figure_motif_relative_to_fullgraph.svg`；主分析 6/24 Holm 显著、固定目标 3/24 Holm 显著、cases 26 事件。
- 2026-12-20：渲染 `REPORT_RQ2_RELATION_FEATURE_INTERACTION.md` 与 `SUPPLEMENT_TABLES.md`（report renderer exit 0）；SVG XML 校验通过。
- 2026-12-20：独立从原始 NPZ/parquet 重算全部 40 组、24 主交互、24 固定目标斜率，`INDEPENDENT_VERIFICATION.json` 全部通过（exit 0，21.2s）。
- 2026-12-21：最终证据提交 `6d23c2baa01f32bcefce22d56dc9691cb06f3376` 已推送（local/remote main 同 SHA）；`INFRA_END.sha256` 与 `INFRA_START.sha256` 无差异；准备 GitHub 结果评论并关闭 Issue #1205。
---
