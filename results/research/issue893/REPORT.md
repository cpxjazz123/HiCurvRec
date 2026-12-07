# Issue #893 REPORT — 对外脱敏发布导出（SANITIZED_RELEASE_EXPORT_V23）

## 1. 方法

`sanitize_release_export.py`：

1. 对 `results/research/issue855..892/**` 做 sha256 快照（排除 `__pycache__` / `.pytest_cache`）。
2. 只读复跑 `results/research/issue892/test_idempotency_seal.py`，日志落 `PYTEST_892_REVERIFY.log`。
3. 用 issue885 的 `build_archive` 重建原始 422 成员流，验证 `84a39626… / 2,522,123 B`。
4. 运行时以 `str(REPO)` 检测仓库根前缀（源码无宿主绝对路径字面量），在 **仅 4 个文件**的成员字节上
   把 67 处前缀替换为 `<REPO_ROOT>`；其余 418 成员原样写入内存 tar.gz（PAX、排序、mtime/uid/gid=0、
   uname/gname 空、mode 0644、gzip mtime=0）。
5. 同一清单构建两次，要求字节完全相同；restore 后逐成员与 422 清单比对。
6. 对 422 成员做全量合规扫描（绝对路径 / 密钥 / 私网 IP / 根前缀残留）与成员名检查。
7. 再快照，要求 `changed_paths=[]`；写 `SANITIZED_RELEASE_EXPORT_V23.json` 并自检不含泄漏文本。

全程内存构建，`tarball_written=false`，未落盘任何归档。

## 2. 结果

- C1：`5 passed`（exit 0）；seal pass=true；PDF/422/原始归档三哈希不变。
- C2：67 处替换（1/5/1/60）；418 成员 sha 等于清单；4 成员等于原文替换结果；脱敏流 `f5ea7a72…`，
  两次构建相同；`2,522,069 B`。
- C3：422 成员扫描 — 绝对路径 0、密钥 0、私网 IP 0、根前缀残留 0；成员名零违规。
- C4：699 文件，`8f9c3671…` 前后一致，`changed_paths=[]`。
- C5：`pytest test_sanitized_release_export.py` → **6 passed, 0 failed, 0 skipped**。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3 results/research/issue893/sanitize_release_export.py` | pass=true | 8.44 s |
| `python3 -m pytest results/research/issue893/test_sanitized_release_export.py -q -p no:cacheprovider` | 6 passed | 10.43 s |

（红阶段：报告缺失导致 collection error，0.14 s，见 `PYTEST_RED.log`。）

## 4. 证据文件

- `SANITIZED_RELEASE_EXPORT_V23.json`：C1 复跑、原始/脱敏归档 sha、67 处检测、逐成员结果、
  422 成员合规、快照、pass=true。
- `sanitize_release_export.py`、`test_sanitized_release_export.py`、`PYTEST.log`、`EXPORT.log`。
- `RUN_LOG.md`、`VERDICT.md`。

## 5. 边界

- 未训练、未使用 GPU、未改 `tools/`（无 MCP 重载）。
- 原始 4 个历史文件在工作树中保持原样（本 issue 禁止修改）；脱敏只发生在内存导出层。
