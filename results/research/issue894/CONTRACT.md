# Issue #894 CONTRACT — 脱敏发布归档流内存还原校验（SANITIZED_TARBALL_RESTORE_V23）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #894 |
| 标题 | 【图结构监督迭代】脱敏发布归档流内存还原校验与 issue893 复验归档（禁训）：验证 f5ea7a72 脱敏包 422/422 还原与零篡改（SANITIZED_TARBALL_RESTORE_V23） |
| 正文 sha256 | `3107e45b8a0858d961645630c8d88942c91b6b4ab327a2469c89a6828137338c` |
| `issue_body.md` | `results/research/issue894/issue_body.md`（1665 bytes） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. INFRA_MODE 与训练判定

- **INFRA_MODE = FROZEN**。"零侵入既有资产"：禁改 `results/research/issue855..893/` 既有文件、禁写二进制归档、仅新增 `results/research/issue894/`。
- **不需要训练**，明确"**严格禁训**"。
- **机制修改范围 = 空**（纯还原校验）。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 数据 | 口径 / 输出 |
|---|---|---|---|---|---|
| C1 | "只读复跑 `issue893/test_sanitized_release_export.py`（6 passed），确认提交后 PDF `4c129a50…`、422 清单 `6bc8d285…`、原始归档流 `84a39626…` 与脱敏流 `f5ea7a72…` 保持不变" | pytest 退出码与通过数；#893 报告与 #892 封印中的四个哈希 | exit=0 且 `6 passed`；四哈希逐字符不变 | 工作树；`issue893/SANITIZED_RELEASE_EXPORT_V23.json`；`issue892/AE_IDEMPOTENCY_SEAL_V23.json` | 日志 `PYTEST_893_REVERIFY.log`；结果写入 `SANITIZED_TARBALL_RESTORE_V23.json.issue893_reverify` |
| C2 | "在内存中对脱敏归档流（`f5ea7a72…`）执行完整解包还原校验：全部 **422/422** 个成员解包成功，其中 **418/422** 个成员还原后的 SHA-256 与工作树原始文件逐字节相等" | 用 #893 导出器在内存重建脱敏流并核对 sha；独立 tarfile 解包；逐成员与 422 清单、工作树比对 | sha=`f5ea7a72…`、bytes=2,522,069；解包 422；418 成员 sha == 清单 == 工作树；成员名/元数据合规 | 422 清单；issue856/857/866/868 原文；#893 报告 | `restore` 段 |
| C3 | "4 个脱敏成员解包后通过 `ast.parse`/`json.loads` 且绝对路径/密钥/私网 IP 命中均为 **0**" | 对解包后的 4 个成员：两个 `.py` 执行 `ast.parse`、两个 `.json` 执行 `json.loads`；合规扫描与 #892/#893 同口径；内容 == 原文替换 `<REPO_ROOT>`；sha == #893 报告值 | 语法全通过；四项命中 0；sha 匹配 | 解包成员 | `sanitized_members`/`compliance` |
| C4 | "核验 `issue855..893` 前后全量文件快照 `changed_paths = []`" | 快照（排除 caches）逐文件 sha256 + 树摘要 | 715 文件；摘要 `2ae9f7dd…` 前后一致；changed=[] | `results/research/issue855..893/**` | `snapshot` |
| C5 | "产出 `SANITIZED_TARBALL_RESTORE_V23.json`、`VERDICT.md` 与只读 `pytest` 单测（`SANITIZED_RESTORE_PASS = true`）；新增测试全绿（0 failed / 0 skipped）" | 报告字段 + pytest | pass=true；0 failed / 0 skipped | 报告 + 测试 | `test_sanitized_tarball_restore.py`；日志 `PYTEST.log` |

## 3. 还原定义

- 脱敏流不落盘（#893 约束）；在内存中调用 #893 的 `build_sanitized_archive(manifest)` 重建，先核对 `sha256=f5ea7a72…`、`bytes=2,522,069`，再做独立 `tarfile` 解包。
- 418 个非脱敏成员：解包字节 sha256 必须等于 422 清单条目与工作树文件；4 个脱敏成员：必须等于原文 `replace(<repo-root>, "<REPO_ROOT>")` 且 sha 等于 #893 报告 `members.sanitized_sha256`。
- 成员元数据：PAX、排序、`mtime=0`、`uid=gid=0`、`uname=gname=""`、mode `0644`；成员名不得为绝对路径/含 `..`/缓存目录。
- 合规模式与 #892/#893 完全一致：`/(home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+`、AKIA/私钥/凭据赋值、私网 IP；另查仓库根前缀残留。

## 4. 影响分析与复用

- #891–#893 的收据未失效；本轮只按 issue 要求复跑 `issue893` 自身（6 passed），另实跑还原校验与 `test_sanitized_tarball_restore.py`。
- 不重跑 #880/#884/#885 构建器与 #889/#890；不重建原始归档（只读 #893 报告中的 `84a39626…` 身份并在 C1 由 #893 测试复核）。
- 不改 `tools/`，无 MCP 重载；不训练，不使用 GPU。
