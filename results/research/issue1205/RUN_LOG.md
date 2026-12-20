# Issue #1205 RUN_LOG

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/1205
- Start state: `OPEN`
- `INFRA_MODE = FROZEN` — Issue 未授权新建/修复公共 Infra；只新增分析脚本、机制专属合约测试、研究输出与证据文件，不改 `tools/stage2_runtime/`、`tools/mcp_shared/`、Stage3 入口、资产与公共准入规则。
- 本 Issue 为分析型机制分析：不重新训练 RQ-VAE/T5，不调用 LLM；复用既有七组正式 per-sample Top-10 hit NPZ。训练步骤不适用（Issue 原文："不重新训练 RQ-VAE/T5，不调用 LLM"）。
- 先冻结 `CONTRACT.md` 与 `DIAGNOSIS.md`，再实现/运行分组与交互分析；不读取新分组结果后调整阈值或特征选择。

## 验收清单（冻结）

- [ ] C1 输入对齐与官方命中数守恒：七个 NPZ 的 global_row/target_item/hit_top10 逐行一致，总体命中数与 `rq2_full_results.json` 一致，记录 SHA-256。
- [ ] C2 任务一完整分层：8 特征按训练固定阈值/类别分组，所有组（含缺失）样本数与七模型 Recall@10，以及单模体相对完整共购图差值；阈值无测试信息。
- [ ] C3 任务二全局交互：8 特征×3 单模体对整体检验、效应量、95% CI、raw p、Holm p、discordant hit 计数；低支持组和可分析 n 记录。
- [ ] C4 任务三固定目标分析：目标固定效应/去均值、来源流行度/历史长度/训练支持控制、覆盖率/可识别目标数、固定目标斜率与校正 p。
- [ ] C5 报告与图：表 1 完整分组、表 2 主/固定目标交互结果、表后紧跟分析、相对完整共购图差值 CI 图（组大小可见、百分点标注）、补充统计 JSON 与案例规则。
- [ ] C6 合约测试：TDD 红→绿，含输入对齐、无测试泄漏阈值、覆盖/命中守恒、配对差、共同难度 vs 相对优势合成对照、固定目标 FE 正确性。
- [ ] C7 证据与交付：脚本/测试/报告/JSON/图已提交并推送；公共 Infra SHA 前后一致；Issue 评论并关闭为 CLOSED。

## 时间线

- 2026-12-20：读取 Issue #1205；确认 `INFRA_MODE=FROZEN`；写入冻结合同、诊断与假设注册表。下一步：写 TDD 合约测试（先红），再实现分析脚本。
