## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..894/` 下既有文件；禁止向仓库写入二进制归档文件；所有新增脚本、日志、JUnit 与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#891`（`AE_MASTER_RUNNER_V23`）已实跑至 `issue890` 共 30 套件 120 tests；
- 此后 `#891`（4 tests）、`#892`（5 tests）、`#893`（6 tests）、`#894`（5 tests）先后完成闭环，尚缺将 `issue855..894` 全部 **34 个 `test_*.py` 套件 / 140 tests** 在同一只读总入口下统一实跑并签发终极封版证书 `GRAND_CLOSURE_PASS = true`。

## 任务目标
1. 只读复跑 `results/research/issue894/test_sanitized_tarball_restore.py`（5 passed），确认提交后 `SANITIZED_RESTORE_PASS = true` 及核心不变量成立。
2. 在单入口只读执行器中按序实跑 `issue855..894` 全部 **34 个 `test_*.py` 套件（140 tests）**，在 `issue875` 前后按快照逐字节恢复 PDF/`.log` 并清理 `issue864/867/870` 临时构建产物，实现 **34 suites / 140 tests / 140 passed / 0 failed / 0 skipped**。
3. 核验执行前后 `issue875` PDF（`4c129a50…`）、422 清单（`6bc8d285…`）、原始归档流（`84a39626…`）与脱敏归档流（`f5ea7a72…`）四项哈希不变，`issue855..894` `changed_paths = []`，并编写只读交叉核验 `pytest` 单测。

## 验收标准
- 34 套件 140 tests 全绿（0 failed / 0 skipped）；
- 新增 `pytest` 单测全绿且 `GRAND_CLOSURE_PASS = true`。
