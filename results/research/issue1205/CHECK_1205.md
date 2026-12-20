# Issue #1205 检查与证据记录

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/1205
- 模式：`INFRA_MODE = FROZEN`
- 分析类型：只读复用 RQ2 正式 per-sample Top-10 hit NPZ + `train.parquet`/测试元数据/内容嵌入；**不重训 RQ-VAE/T5，不调用 LLM**（Issue 原文明确要求）。
- Issue 原文依据： “不重新训练 RQ-VAE/T5，不调用 LLM，不使用模型预测结果定义关系特征或分组阈值”；“不重新训练推荐模型”；“固定本 Issue 的分析方案后再读取新增分组结果”。

## 执行命令、日志、退出码与时间

| 阶段 | 命令 | 日志/证据（仓库内路径） | 退出码 / 结果 | 时间（UTC） |
|---|---|---|---|---:|
| TDD red | `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tools/research/tests/test_rq2_relation_feature_interaction.py -q` | `results/research/rq2_relation_feature_interaction/logs/tdd_red.txt` | exit 2，collection `ModuleNotFoundError`（实现前预期红） | 2026-12-20 |
| 初始合约测试绿 | 同上 | `.../logs/tdd_green.txt` | exit 0，`8 passed in 1.43s` | 2026-12-20 |
| 完成零值分组合同修正 | 同上 | `.../logs/tdd_green_after_zero_fix.txt` | exit 0，`8 passed in 1.40s` | 2026-12-20 |
| 正式分析（最终结果） | `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction.py` | `.../logs/analysis_run.log`、`.../logs/analysis_run_meta.txt`、`.../logs/analysis_start_utc.txt`、`.../logs/analysis_end_utc.txt`、`.../logs/analysis_exit_code.txt` | exit 0；`24.6s`；`elapsed=24.55s`；`6` 主 Holm 显著、`3` 固定目标 Holm 显著、`26` 案例 | 2026-12-20T13:10:38Z → 13:11:05Z |
| 报告/补充表渲染 | `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction_report.py` | `.../logs/report_run.log` | exit 0；报告 21,533 chars、补充表 55,706 chars | 2026-12-20 |
| 独立原始产物复核 | 使用 `tools/research/rq2_relation_feature_interaction.py` 的纯函数重新加载原始 NPZ/table/resources 并重算（脚本见 `logs/independent_verification_run.log`） | `results/research/issue1205/INDEPENDENT_VERIFICATION.json`、`.../logs/independent_verification_run.log` | exit 0；对齐/总体 recall/阈值/40 组计数与 recall/24 主检验/24 固定目标斜率全部一致；`all_passed=true` | 2026-12-20（21.2s） |
| SVG 结构检查 | 解析 `figure_motif_relative_to_fullgraph.svg` XML 并检查 8 个特征标题 | console + `figure_data.json` | `svg_valid=True`，`viewBox="0 0 1500 2050"`，`missing_feature_titles=[]` | 2026-12-20 |
| 公共 Infra 完整性 | 按 `CONTRACT.md` 比较起始与结束 `sha256sum` | `results/research/issue1205/INFRA_START.sha256`、`INFRA_END.sha256`、`INFRA_DIFF.txt` | 无变更（`diff` 为空） | 关闭前 |
| 提交前 guard | `python3 tools/commit_guard.py` | 见提交输出 | exit 0 | 提交前 |

环境版本（运行元数据）：Python 3.9.25，numpy 2.0.2，pandas 2.3.3，scipy 1.13.1。

## 合同审计修正记录（透明记录）

初次正式运行（26.1s，已被本次运行覆盖）暴露一个合同/实现不一致：训练集的 `(history[-1], target)` 对在共购资源中全部可见，因此 `copurchase_lift` 训练集无零值；而测试集有 **17,403/24,772（70.25%）** 个零值事件（均为训练期未见无向共购对）。初版实现把 zero 组错误限定为“仅当训练集出现零值才建立”，导致这些测试零值被混进 `Q1`，不符合 Issue 原文“大量相同值尤其为零时独立划出零值组”。随后在**不改变任何阈值数值、不读取测试分位数、不改变特征定义**的前提下，将精确零值组改为所有连续特征统一无条件隔离（阈值仍只用训练非零值），同步修正 `CONTRACT.md`、合约测试与实现并重跑；最终报告、JSON、图均来自重跑（exit 0）。`copurchase_lift` 最终分组为 `zero=17,403 / Q1=3,598 / Q2=2,057 / Q3=955 / Q4=759`，`neighbor_jaccard` 为 `zero=1,442 / Q1=10,704 / Q2=4,815 / Q3=3,840 / Q4=3,971`。所有其它特征训练/测试零值逻辑与阈值不变。

## 关键复核结果

- 对齐：七 NPZ `global_row` 0..24771、`target_item` 与 `test.parquet` 逐行一致；命中总数 `tiger=2345, full_graph=2469, p4=2558, k13=2205, c4=2450, uniform_fusion=2459, task_fusion=2579`；官方 `rq2_full_results.json` formal 与 diagnostic 双重一致。
- 表 1：8 特征共 **40 个非空组** + Overall；所有组覆盖 24,772 事件；最小 n=176（next_dist_similarity/missing），最小目标数=93；低支持组数=0；全部模型按组命中求和=总体命中数（合约断言 + 独立复核）。
- 主分析：24 个特征×单模体对整体检验，Holm 校正后 6 个显著：`copurchase_lift p4_vs_k13`、`copurchase_lift k13_vs_c4`、`neighbor_jaccard p4_vs_k13`、`next_dist_similarity p4_vs_k13`、`next_dist_similarity k13_vs_c4`、`transition_directionality p4_vs_k13`；P4−C4 三对全部无 Holm 显著。
- 固定目标分析：24 个斜率检验 Holm 后 3 个显著：`brand_same p4_vs_k13`（3.176pp same-vs-different，覆盖 33.3%，8,238 事件/905 目标；主分析 Holm=0.781 不显著，仅作有限证据）、`copurchase_lift p4_vs_k13`（+1.113pp/1SD，Holm=0.0027，60.1% 覆盖，14,895 事件/1,881 目标）、`copurchase_lift k13_vs_c4`（−1.043pp/1SD，Holm=0.0014，同覆盖）。
- 同时通过主分析与固定目标检验：**仅 `copurchase_lift` 的 P4−K1,3 与 K1,3−C4 两对**；因此可在这两个具体关系/模体对上有条件地声称关系特征改变相对预测优势；其余主显著项在固定目标控制后不显著或仅方向性一致。
- 独立复核从原始 NPZ 与 `train.parquet/test.parquet` 重算：所有 24 主检验的 range/raw Wald p、所有 24 固定目标斜率/raw p、全部 40 组样本数与七模型 Recall 均与 `results.json` 在容差内一致；`INDEPENDENT_VERIFICATION.json` 中 `all_passed=true`。
- 输出文件：`REPORT_RQ2_RELATION_FEATURE_INTERACTION.md`、`SUPPLEMENT_TABLES.md`、`results.json`、`thresholds.json`、`alignment_audit.json`、`feature_audit.json`、`cases.json`、`figure_data.json`、`figure_motif_relative_to_fullgraph.svg`。
- 未修改公共 Infra：`tools/mcp_shared/`、`tools/stage2_runtime/`、`tools/stage2_identity/`、`tools/stage3_runtime/`、资产、Stage3 入口、`CLAUDE.md`、Skill；结束哈希与 `INFRA_START.sha256` 相同。
