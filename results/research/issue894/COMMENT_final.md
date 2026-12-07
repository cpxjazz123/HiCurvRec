## #894 完成（脱敏归档流内存还原校验，禁训）：`SANITIZED_RESTORE_PASS = true`，5 passed

**未训练；未改 `issue855..893` 任何既有文件；未落盘任何归档。**

- **C1 复验**：只读复跑 `issue893/test_sanitized_release_export.py` → exit 0、**6 passed**；
  PDF `4c129a50…`、422 清单 `6bc8d285…`、原始流 `84a39626…`、脱敏流 `f5ea7a72…` 全部不变。
- **C2 还原**：内存重建脱敏流 `f5ea7a72… / 2,522,069 B`；独立解包 **422/422** 成员；
  **418/422** 成员 sha 与清单及工作树逐字节相等；成员名排序、元数据（mtime/uid/gid/uname/mode）合规。
- **C3 脱敏成员**：4 个（issue856/857/866/868）内容 == 原文替换 `<REPO_ROOT>`，sha 与 #893 一致；
  两个 `.py` `ast.parse`、两个 `.json` `json.loads` 通过；绝对路径/密钥/私网 IP/根前缀残留均为 **0**。
- **C4 零篡改**：`issue855..893` **715 文件**，树摘要 `2ae9f7dd…` 前后一致，`changed_paths=[]`。
- **C5 自测**：`test_sanitized_tarball_restore.py` → **5 passed / 0 failed / 0 skipped**。

证据：`results/research/issue894/`（`SANITIZED_TARBALL_RESTORE_V23.json`、还原校验器、测试、`VERDICT.md`、`REPORT.md`）。
