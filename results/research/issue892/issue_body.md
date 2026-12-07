## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..891/` 下既有文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#891`（`AE_MASTER_RUNNER_V23`）已通过单入口实跑 `issue855..890` 全部 30 套件 120 tests 并保持全部不变量不变，但 `issue891` 自身（第 31 套件 `test_ae_master_runner.py`）提交后尚缺只读复验；
- 同时，尚缺一份针对全系列核心只读构建器与校验器（`#880` 379 清单、`#884` 422 清单、`#885` 422 内存归档流、`#889` AST 规格、`#890` 套件目录）的联合幂等性封印报告。

## 任务目标
1. 只读复跑 `results/research/issue891/test_ae_master_runner.py`（4 passed），确认提交后 `AE_MASTER_READY = true`、PDF `4c129a50…`、422 文件摘要 `6bc8d285…` 与归档流 `84a39626…` 保持逐字节不变。
2. 在内存或隔离临时上下文中联合校验核心构建输出（379 清单、422 清单、422 `tar.gz` 归档流、`ENV_REPRO_SPEC_V23`、`AE_SUITE_CATALOG_V23`）的确定性重算与提交文件逐字节一致（零漂移、零绝对路径/密钥/IP 泄露）。
3. 核验 `issue855..891` 前后全量文件快照 `changed_paths = []`，产出 `AE_IDEMPOTENCY_SEAL_V23.json`、`VERDICT.md` 与只读 `pytest` 单测（`IDEMPOTENCY_SEAL_PASS = true`）。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `issue855..891` 零篡改且 `IDEMPOTENCY_SEAL_PASS = true`。
