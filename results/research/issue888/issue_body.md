## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..887/` 下既有文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#887`（`RELEASE_TAG_READINESS_V23`）已签发 `RELEASE_TAG_READY = true`，但 `issue887` 自身提交后尚缺只读复验；
- 同时，面向会议 Artifact Evaluation（ACM Artifacts Evaluated – Functional / Reusable / Available）的逐条自评矩阵与标准化引用元数据（`CITATION_V23.cff` 草案）尚未归档。

## 任务目标
1. 只读复跑 `results/research/issue887/test_release_tag_readiness.py`（4 passed），确认提交后 `PDF 4c129a50…`、`422 文件摘要 6bc8d285…`、`归档流 84a39626…` 与 `RELEASE_TAG_READY = true` 均保持成立。
2. 对照 ACM AE 三项徽章（Available / Functional / Reusable）逐条映射仓库已有只读证据（`#875` PDF、`#878` README、`#880/#884` 清单、`#881/#885` 打包还原、`#883/#886` 19 套件 75 tests、`#887` 合规扫描），生成 `AE_BADGE_EVALUATION_V23.json` 与 `AE_BADGE_EVALUATION_V23.md`。
3. 在 `results/research/issue<new>/` 内生成无绝对路径/密钥泄露的 `CITATION_V23.cff`（草案）并编写只读 `pytest` 单测核验徽章证据引用完整性与 `issue855..887` 零篡改。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `AE_BADGE_EVALUATION_V23.json` 全部徽章项 `status = PASS` 且 `issue855..887` 零篡改。
