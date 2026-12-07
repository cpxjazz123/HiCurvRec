# Issue #895 CONTRACT — 全系列 34 套件终极联合封版（AE_GRAND_CLOSURE_V23）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #895 |
| 标题 | 【图结构监督迭代】全系列 34 套件终极联合封版归档（禁训）：复验 issue894 并单入口实跑 issue855..894 全部 140 项测试（AE_GRAND_CLOSURE_V23） |
| 正文 sha256 | `807af5f7951eb6da2fe76e75b0391c47e23b98ff3a90843a40594a05aa9c788c` |
| `issue_body.md` | `results/research/issue895/issue_body.md`（1659 bytes） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. INFRA_MODE 与训练判定

- **INFRA_MODE = FROZEN**。"零侵入既有资产"：禁改 `results/research/issue855..894/` 既有文件、禁写二进制归档、仅新增 `results/research/issue895/`。
- **不需要训练**，明确"**严格禁训**"。
- **机制修改范围 = 空**（纯联合封版执行）。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 数据 | 口径 / 输出 |
|---|---|---|---|---|---|
| C1 | "只读复跑 `issue894/test_sanitized_tarball_restore.py`（5 passed），确认提交后 `SANITIZED_RESTORE_PASS = true` 及核心不变量成立" | pytest 退出码与通过数；`issue894/SANITIZED_TARBALL_RESTORE_V23.json.sanitized_restore_pass` | exit=0 且 `5 passed`；pass=true | 工作树 | 预检日志 `PRECHECK.log`；结果写入报告 `issue894_precheck` |
| C2 | "在单入口只读执行器中按序实跑 `issue855..894` 全部 **34 个 `test_*.py` 套件（140 tests）**…实现 **34 suites / 140 tests / 140 passed / 0 failed / 0 skipped**" | 每个套件独立进程 + JUnit XML 解析；逐套件后按运行前快照恢复被改文件、删除新建产物 | 34/140/140；failed=errors=skipped=0；每套件 exit=0、passed=tests | 34 个 `test_*.py`；运行前快照 | `run_all_34_suites.py`；`suite_logs/`、`junit/`；报告 `suites`/`totals` |
| C3 | "核验执行前后 `issue875` PDF（`4c129a50…`）、422 清单（`6bc8d285…`）、原始归档流（`84a39626…`）与脱敏归档流（`f5ea7a72…`）四项哈希不变" | 运行后重建/重算四项；与常量比较 | 四项逐一相等且 `match=true` | issue875 PDF；422 清单；issue885 `build_archive`；issue893 `build_sanitized_archive` | 报告 `invariants` |
| C4 | "`issue855..894` `changed_paths = []`" | 运行前后快照逐文件 sha256 + 树摘要 | 731 文件；摘要 `2c0f483d…` 前后一致；changed=[] | `results/research/issue855..894/**` | 报告 `tamper` |
| C5 | "编写只读交叉核验 `pytest` 单测；新增 pytest 单测全绿且 `GRAND_CLOSURE_PASS = true`" | `test_ae_grand_closure.py` 实跑；报告 `grand_closure_pass` | 0 failed / 0 skipped；pass=true | 报告 + JUnit/日志 + 重算不变量 | `test_ae_grand_closure.py`；日志 `PYTEST.log` |

## 3. 执行定义

- 预检：先单独运行 `issue894/test_sanitized_tarball_restore.py`（该套件会连锁复验 issue893→892→891）。
- 套件集合：`results/research/issue855..894/**/test_*.py`，按路径排序，共 34 个；每个套件单独 `pytest -q --junitxml`，日志保存命令行与完整输出。
- 逐套件调和：每跑完一个套件，按运行前内存快照恢复所有被修改的既有文件、删除所有新建文件（排除 `__pycache__`/`.pytest_cache`），保证后续 manifest/README/快照类校验看到干净的冻结树；issue875 的 PDF/`.log` 与 issue864/867/870 的临时构建产物由此自动处理。
- 不变量：PDF sha、422 entries digest、issue885 原始归档流 sha/bytes、issue893 脱敏归档流 sha/bytes；四项必须等于常量。

## 4. 影响分析与复用

- #891–#894 的收据未失效；本轮按 issue 要求实跑全部 34 个套件（这是 issue 的核心要求），另写交叉核验测试。
- 不改 `tools/`，无 MCP 重载；不训练，不使用 GPU。
