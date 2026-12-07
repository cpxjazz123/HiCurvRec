# Issue #894 REPORT — 脱敏归档流内存还原校验（SANITIZED_TARBALL_RESTORE_V23）

## 1. 方法

`verify_sanitized_restore.py`：

1. 对 `results/research/issue855..893/**` 做 sha256 快照（排除 `__pycache__` / `.pytest_cache`）。
2. 只读复跑 `issue893/test_sanitized_release_export.py`（6 passed），日志落 `PYTEST_893_REVERIFY.log`。
3. 读取 #893 报告与 #892 封印，核对 PDF/422/原始流/脱敏流四个哈希。
4. 通过 #893 导出器在内存重建脱敏流，核对 `f5ea7a72… / 2,522,069 B`。
5. 用独立 `tarfile` 在内存解包：422 成员；418 成员 sha 与清单及工作树逐字节相等；
   4 个脱敏成员与 `原文.replace(<repo-root>, "<REPO_ROOT>")` 相等、sha 匹配 #893、`ast.parse`/`json.loads` 通过。
6. 对 4 个脱敏成员做绝对路径/密钥/私网 IP/根前缀扫描；检查成员名与元数据。
7. 再快照，要求 `changed_paths=[]`；写 `SANITIZED_TARBALL_RESTORE_V23.json` 并自检。

全程内存操作，`tarball_written=false`。

## 2. 结果

- C1：`6 passed`；四哈希不变。
- C2：422/422 解包成功；418/422 原始哈希匹配；成员名排序、元数据合规。
- C3：4 成员语法通过；四项合规命中均为 0。
- C4：715 文件，`2ae9f7dd…` 前后一致，`changed_paths=[]`。
- C5：`pytest test_sanitized_tarball_restore.py` → **5 passed, 0 failed, 0 skipped**。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3 results/research/issue894/verify_sanitized_restore.py` | pass=true | 12.91 s |
| `python3 -m pytest results/research/issue894/test_sanitized_tarball_restore.py -q -p no:cacheprovider` | 5 passed | 18.61 s |

（红阶段：报告缺失导致 collection error，0.14 s，见 `PYTEST_RED.log`。）

## 4. 证据文件

- `SANITIZED_TARBALL_RESTORE_V23.json`：四哈希、流重建、422 解包、418 哈希、4 成员语法/合规、快照、pass=true。
- `verify_sanitized_restore.py`、`test_sanitized_tarball_restore.py`、`PYTEST.log`、`VERIFY.log`。
- `RUN_LOG.md`、`VERDICT.md`。

## 5. 边界

- 未训练、未使用 GPU、未改 `tools/`（无 MCP 重载）。
- 原始文件保持原样；脱敏与还原均在内存完成，未落盘归档。
