# Issue #895 REPORT — 全系列 34 套件终极联合封版（AE_GRAND_CLOSURE_V23）

## 1. 方法

`run_all_34_suites.py`：

1. 预检：单独只读运行 `issue894/test_sanitized_tarball_restore.py`（5 passed）。
2. 对 `results/research/issue855..894/**` 做运行前内存快照（731 文件）。
3. 按路径顺序运行全部 34 个 `test_*.py`：每个套件独立进程、独立 JUnit XML 与完整日志。
4. 每套件结束后按快照调和：恢复被修改的既有文件、删除新建文件与空目录（排除 `__pycache__`/`.pytest_cache`），
   从而自动处理 issue875 PDF/`.log` 与 issue864/867/870 的临时构建产物。
5. 运行后重算四项不变量：PDF sha、422 entries digest、issue885 原始归档流、issue893 脱敏归档流。
6. 再快照、比较逐文件 sha256 与树摘要；写 `AE_GRAND_CLOSURE_V23.json/md`。

## 2. 结果

- 预检：`5 passed`。
- 34 suites / 140 tests / 140 passed / 0 failed / 0 errors / 0 skipped；套件墙钟 93.21 s。
- 恢复：issue875 的 PDF 与 `.log`（2 个既有文件）；删除 9 个新建构建产物。
- 不变量：PDF `4c129a50…`、422 `6bc8d285…`、原始流 `84a39626…`、脱敏流 `f5ea7a72…`；match=true。
- 快照：731 文件，`2c0f483d…` 前后一致，`changed_paths=[]`。
- 交叉核验：`pytest test_ae_grand_closure.py` → **5 passed, 0 failed, 0 skipped**。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3 results/research/issue895/run_all_34_suites.py` | pass=true | 139.50 s（内含预检 15.27 s + 套件 93.21 s） |
| `python3 -m pytest results/research/issue895/test_ae_grand_closure.py -q -p no:cacheprovider` | 5 passed | 3.30 s |

（红阶段：报告缺失导致 collection error，0.14 s，见 `PYTEST_RED.log`。）

## 4. 证据文件

- `AE_GRAND_CLOSURE_V23.json/md`：预检、34 套件逐条结果、totals、四项不变量、恢复/删除清单、快照、pass=true。
- `suite_logs/`（34）、`junit/`（34）、`PRECHECK.log`、`CLOSURE.log`、`PYTEST.log`。
- `run_all_34_suites.py`、`test_ae_grand_closure.py`、`RUN_LOG.md`、`VERDICT.md`。

## 5. 边界

- 未训练、未使用 GPU、未改 `tools/`（无 MCP 重载）。
- 只读执行；冻结树在运行后逐字节恢复，`changed_paths=[]`。
