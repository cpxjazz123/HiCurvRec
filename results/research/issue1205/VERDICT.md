# Issue #1205 VERDICT

## 逐条验收

| 条目 | Issue 要求 | 实际值 | 证据（路径/sha256/命令） | 判定 |
|---|---|---|---|---|
| C1 输入对齐 | 核对 24,772 事件、global_row/target_item/test history/七 NPZ 严格对齐；总体命中数与官方一致；行为统计仅来自 train | 七 NPZ 逐行一致；命中数 2345/2469/2558/2205/2450/2459/2579 等于官方 formal+diagnostic；输入 SHA-256 记录；无重复购买；训练未见有向对 21,821 (88.09%)、无向对 17,403 (70.25%)；源/目标无训练转移 61/93 | `results/research/rq2_relation_feature_interaction/alignment_audit.json`、`results.json`、`results/research/issue1205/INDEPENDENT_VERIFICATION.json`；`tools/research/rq2_relation_feature_interaction.py` sha256 见提交 | **PASS** |
| C2 任务一完整分层 | 8 特征固定训练阈值/类别分组；所有组报告样本量+七模型 Recall@10；单模体相对完整图差值；记录缺失/支持度 | 40 个非空组+Overall 全部输出；覆盖 24,772；最小 n=176、最小目标数=93；低支持组=0；阈值/缺失/零值/差值及 discordant 计数见 JSON/S1/S2 | `results/research/rq2_relation_feature_interaction/{results.json,thresholds.json,feature_audit.json,SUPPLEMENT_TABLES.md}` | **PASS** |
| C3 任务二主交互 | 8×3=24 个整体交互检验；效应量、95% CI、raw/Holm p；discordant hits；低支持与样本量 | 24 项均按 `target_item` 聚类稳健 Wald 检验；Holm 显著 6 项（copurchase_lift p4-k13/k13-c4，neighbor_jaccard p4-k13，next_dist p4-k13/k13-c4，transition_direction p4-k13）；P4-C4 无显著；discordant 全组计数见 S2 | `results/research/rq2_relation_feature_interaction/results.json`（`main_interaction_tests`）、`REPORT_RQ2_RELATION_FEATURE_INTERACTION.md` 表 2A、`SUPPLEMENT_TABLES.md` 表 S2/S3、`results/research/issue1205/INDEPENDENT_VERIFICATION.json` | **PASS** |
| C4 任务三固定目标 | 同一真实目标内比较；目标 FE/去均值；控制来源流行度/历史长度/训练支持；报告覆盖率/样本/目标数；不以目标分层总体比较替代交互 | 24 固定目标斜率；Holm 显著 3 项（brand_same p4-k13 33.3% 覆盖/905 目标；copurchase_lift p4-k13 & k13-c4 60.1% 覆盖/1,881 目标）；仅 copurchase_lift 两对同时通过主+固定目标；目标 FE+3 控制逐项记录 | `results/.../results.json`（`fixed_target_interaction_tests`、`fixed_target_controls`、`fixed_target_feature_transforms`）、`REPORT...md` 表 2B、`SUPPLEMENT_TABLES.md` 表 S4、`INDEPENDENT_VERIFICATION.json` | **PASS** |
| C5 报告/图/补充/案例 | 表 1、表 2、CI 图（组大小可见、百分点）、阈值/缺失/对齐/discordant/同目标案例/完整 JSON；一张表紧跟分析；案例抽样规则提前固定 | 报告含完整表 1、表 2A/2B、图 1、案例表、结论；补充表 S0–S6 完整；SVG XML 有效（viewBox 1500×2050，8 标题齐全）；案例触发 6 主/3 固定显著，共 26 事件，按固定极端组+global_row 升序抽样；明确不推断购买动机 | `results/research/rq2_relation_feature_interaction/REPORT_RQ2_RELATION_FEATURE_INTERACTION.md`、`SUPPLEMENT_TABLES.md`、`figure_motif_relative_to_fullgraph.svg`、`figure_data.json`、`cases.json`、`CHECK_1205.md` | **PASS** |
| C6 合约测试与复核 | 输入对齐、无测试泄漏阈值、覆盖/命中守恒、配对差、共同难度 vs 相对优势合成对照、固定目标 FE；TDD 先红后绿 | TDD red `ModuleNotFoundError` → 最终 `8 passed in 1.40s`；独立从原始 NPZ/parquet 重算 40 组、24 主交互、24 固定目标斜率全部一致（`all_passed=true`）；真实运行 exit 0，耗时 24.6s | `tools/research/tests/test_rq2_relation_feature_interaction.py`、`results/.../logs/tdd_red.txt`、`tdd_green_after_zero_fix.txt`、`INDEPENDENT_VERIFICATION.json`、`CHECK_1205.md` | **PASS** |
| C7 交付与关闭 | 脚本/测试/报告/JSON/图提交推送；公共 Infra 不变；评论并关闭 Issue 为 CLOSED | 交付提交 `6d23c2baa01f32bcefce22d56dc9691cb06f3376` 已推送，local/remote `main` 同 SHA；公共 Infra `INFRA_DIFF.txt` 为空；Issue 评论与关闭记录见 GitHub | `results/research/issue1205/INFRA_END.sha256`、`INFRA_DIFF.txt`、`results/research/issue1205/COMMENT_RESULT.md`、GitHub issue | **PASS** |

## 结论复核（从原始产物重算）与解释

- 复核方法：不引用报告数字作为输入，重新加载 `results/stage0_build_parquet_2018/test.parquet`、七组 `per_sample/*_top10_hits.npz`、`train.parquet` 与既有 `rq2_relation_preference.py` 特征函数，重算总体命中/Recall、所有组样本数与七模型 Recall、全部 24 个主交互 range/Wald p、全部 24 个固定目标斜率/raw p；结果见 `results/research/issue1205/INDEPENDENT_VERIFICATION.json`，`all_passed=true`。报告与 `results.json` 数值一致（np 容差）。
- 结论前提：复用 RQ2 既有 24,772 个 Instruments 测试事件与正式七组 per-sample hit；八特征按既有实现由训练交互与真实 metadata 构建；阈值只用训练数据（无测试泄漏）；多重检验为 24 项 family Holm；target-item 聚类稳健推断；固定目标检验仅使用目标内特征有变异的事件。
- 样本内 vs 泛化：本轮为同一既有 Instruments 测试集上的探索性机制分析；没有独立未使用数据集（Issue 也要求如无则如实报告），因此不声称跨数据集泛化。发现的稳健信号（共购 Lift 的 P4−K1,3 与 K1,3−C4）是待独立数据复核的条件性结论。
- 负向结果保留：P4−C4 无任何 Holm 显著交互；`neighbor_jaccard`、`next_dist_similarity`、`transition_directionality` 的主分析显著在固定目标控制后不显著；`brand_same` 固定目标显著但主分析不显著且覆盖率仅 33.3%；不把这些包装为支持关系偏好的证据。
- 知识增量：从 K-Means 两群组“组内比较”推进到 8 特征×3 单模体对的整体交互检验与目标内 FE 检验；明确了哪些关系特征改变相对优势、哪些可能由目标/上下文/覆盖度解释，并保留原有点对命中互补性结论而不夸大。

## 关闭前五问（§6.4）

1. **所有生产代码是否已经实现？** 是。分析实现 `tools/research/rq2_relation_feature_interaction.py`、报告渲染器 `rq2_relation_feature_interaction_report.py`、合约测试 `tools/research/tests/test_rq2_relation_feature_interaction.py` 均为真实执行代码；本 Issue 不修改模型/Stage2/Stage3 生产面（Issue 明确不重训推荐模型）。
2. **所有必要测试是否实际执行？** 是。TDD red 记录在案，最终合约测试 `8 passed in 1.40s`（exit 0），正式分析与报告渲染 exit 0，独立原始产物复核 `all_passed=true`（exit 0），SVG XML 校验通过。日志见 `results/research/rq2_relation_feature_interaction/logs/` 与 `CHECK_1205.md`。
3. **所有规定的训练是否完成？** 不适用且按 Issue 要求不执行：Issue 原文“不重新训练 RQ-VAE/T5，不调用 LLM”“这个实验不需要重新训练推荐模型”，因此没有可训练的新模型，复用既有 24,772 测试事件与七组正式 hit 是正确协议。
4. **Infra 边界是否遵守？** 是。`INFRA_MODE=FROZEN`；未修改 `tools/mcp_shared/`、`tools/stage2_runtime/`、`tools/stage2_identity/`、`tools/stage3_runtime/`、`assets/`、Stage3 入口、`CLAUDE.md`、Skill；`INFRA_END.sha256` 与 `INFRA_START.sha256` 对比无差异（`INFRA_DIFF.txt` 为空）。
5. **是否仍然存在可执行的未完成任务？** 否（关闭时按 C1–C7 验收与关闭评论完成）；本 Issue 的探索性分析边界与无独立数据集限制已在报告中明确，不能据此伪造泛化或机制训练结论。

## 合同修正透明声明

初版实现曾按“训练集是否有零值”决定是否建 `zero` 组，审计发现训练集共购对无零值但测试集 70.25% 共购 Lift 为未见对零值，与 Issue 原文“大量相同值尤其为零时独立划出零值组”不符；按 Issue 原文无条件固定精确零值组（阈值仍只用训练非零值，所有连续特征统一）后重跑全部正式分析，最终结果来自修正后的重跑。该修正不基于结果方向选择特征或阈值，所有 40 组、24 主检验与 24 固定目标检验完整报告。
