## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..888/` 下既有文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#888`（`AE_BADGE_EVALUATION_V23`）已自评通过 ACM AE Available/Functional/Reusable 三项徽章，但 `issue888` 自身提交后尚缺只读复验；
- 同时，审稿与 AE 复现者尚缺一份基于 AST/导入扫描的只读依赖与工具链规格说明（`ENV_REPRO_SPEC_V23.json` 与 `REPRO_PLAYBOOK_V23.md`，明确仅只读测试所需依赖 vs 训练所需依赖与 LaTeX 宏包）。

## 任务目标
1. 只读复跑 `results/research/issue888/test_badge_evaluation.py`（4 passed），确认提交后 `AE_BADGES_READY = true`、PDF `4c129a50…`、422 文件摘要 `6bc8d285…` 与归档流 `84a39626…` 逐字节不变。
2. 对 `stage2_RQ-VAE/` 五模体代码树、`results/research/issue855..888/` 测试脚本与 `papers/` LaTeX 源码做只读 AST/导入扫描，提取全部第三方库、CLI 工具与 LaTeX 宏包清单，产出 `ENV_REPRO_SPEC_V23.json` 与 `REPRO_PLAYBOOK_V23.md`（零绝对路径/密钥/私网 IP）。
3. 编写只读 `pytest` 单测核验 `issue888` 复验结果、依赖清单与源码 AST 导入一致性及 `issue855..888` 零篡改。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `issue855..888` 零篡改且 `ENV_REPRO_SPEC_V23` 零绝对路径/密钥/IP 泄露。
