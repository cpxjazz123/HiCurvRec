## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..890/` 下既有文件；所有新增脚本、JUnit/日志与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#890`（`AE_SUITE_CATALOG_V23`）盘点了 `issue855..889` 共 **29 个只读测试套件 / 116 tests**，加上 `#890` 自身 `test_ae_suite_catalog.py`（4 tests）共计 **30 个套件 / 120 tests**；
- 此前尚无单入口脚本将这全部 **30 个 `test_*.py`（含 24 项历史只读自检与链式套件）** 在一次运行中全量实际执行并保持 PDF 与 422 文件不变量。

## 任务目标
1. 只读复跑 `results/research/issue890/test_ae_suite_catalog.py`（4 passed），确认提交后目录与不变量成立。
2. 编写单入口只读执行器（如 `run_all_30_suites.py`），按序执行 `issue855..890` 全部 **30 个 `test_*.py` 套件（120 tests）**，在执行 `issue875` LaTeX 测试前后按快照逐字节恢复 PDF，确保全部 **30 suites / 120 tests / 120 passed / 0 failed / 0 skipped**。
3. 验证执行前后 `issue875` PDF（`4c129a50…`）、422 文件摘要（`6bc8d285…`）与归档流（`84a39626…`）逐字节不变且 `issue855..890` `changed_paths = []`，产出 `AE_MASTER_RUNNER_V23.json/md` 与交叉核验单测。

## 验收标准
- 30 套件 120 tests 全绿（0 failed / 0 skipped）；
- 新增 `pytest` 单测全绿且 `issue855..890` 零篡改。
