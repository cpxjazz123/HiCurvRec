# Issue #893 CONTRACT — 对外脱敏发布导出（SANITIZED_RELEASE_EXPORT_V23）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #893 |
| 标题 | 【图结构监督迭代】对外脱敏发布导出校验与 issue892 复验归档（禁训）：消除 4 个历史绝对路径文件的发布包泄露（SANITIZED_RELEASE_EXPORT_V23） |
| 正文 sha256 | `391726ec493d647fada982d3a4177a6840f976269b406cc39614487fe1fa7e5c` |
| `issue_body.md` | `results/research/issue893/issue_body.md`（1752 bytes） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. INFRA_MODE 与训练判定

- **INFRA_MODE = FROZEN**。Issue 约束："**零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..892/` 下既有文件；禁止向仓库写入二进制归档文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`"。无 Infra 新建/修复授权。
- **不需要训练**，且明确"**严格禁训**"。
- **机制修改范围 = 空**（纯导出校验）。新增仅 `results/research/issue893/` 下的脚本、报告与测试；`issue855..892` 逐字节不变；不落盘任何 `.tar/.tar.gz/.tgz`。

## 2. 验收清单（逐条冻结）

| 编号 | 原文要求 | 判据（机械可复算） | 阈值 | 数据 | 口径 / 输出 |
|---|---|---|---|---|---|
| C1 | "只读复跑 `results/research/issue892/test_idempotency_seal.py`（5 passed），确认提交后 `IDEMPOTENCY_SEAL_PASS = true`、PDF `4c129a50…`、422 清单 `6bc8d285…` 与原始归档流 `84a39626…` 不变" | `python3 -m pytest -q -p no:cacheprovider results/research/issue892/test_idempotency_seal.py`；`issue892/AE_IDEMPOTENCY_SEAL_V23.json` 的 `idempotency_seal_pass`/`invariants` | exit=0 且 `5 passed`；pass=true；三哈希逐字符不变 | 工作树；issue892 seal JSON；issue884 422 清单；issue875 PDF | 日志 `PYTEST_892_REVERIFY.log`；结论写入 `SANITIZED_RELEASE_EXPORT_V23.json.issue892_reverify` |
| C2 | "纯内存脱敏导出器，仅对上述 4 个文件在内存中将 67 处绝对路径规范化为相对路径/`<REPO_ROOT>` 占位符，其余 **418/422** 个成员保持逐字节不变，生成确定性脱敏内存 `tar.gz` 流（两次构建 SHA-256 完全一致）" | 运行时检测仓库根前缀（不写死绝对路径字面量）；仅 4 文件替换为 `<REPO_ROOT>`；逐成员与 422 清单比对；同一清单构建两次 | 检测集合 = 4 文件、计数 1/5/1/60、总计 67；418 成员 sha == 清单；4 成员内容 == 原文替换结果；两次 sha256 相等；`tarball_written=false` | 422 清单 + 工作树 422 文件；issue885 原始归档流 | 导出器 `sanitize_release_export.py`；结果写入 `SANITIZED_RELEASE_EXPORT_V23.json.sanitization/archive` |
| C3 | "对脱敏后的全部 422 个成员执行全量合规扫描，确认 **0 绝对路径命中 / 0 密钥命中 / 0 私网 IP 命中**" | 对 422 成员解码文本 + 成员名扫描；模式与 #892 `release_content_audit` 完全一致（绝对路径 `/(home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/…`、AKIA/私钥/凭据赋值、私网 IP）；另查仓库根前缀残留 | 三项命中均为 0；成员名违规 `[]`；根前缀残留 0 | 脱敏内存流的 422 成员 | 结果写入 `compliance`；`clean=true` |
| C4 | "`issue855..892` 零篡改" | 前后快照（排除 `__pycache__`/`.pytest_cache`，与 #889/#890/#891/#892 同口径）逐文件 sha256 + 树摘要 | `changed_paths=[]`；699 文件；摘要 `8f9c3671…` 前后一致 | `results/research/issue855..892/**` | `snapshot` |
| C5 | "产出 `SANITIZED_RELEASE_EXPORT_V23.json`、`VERDICT.md` 与只读 `pytest` 单测；新增 `pytest` 只读测试全绿（0 failed / 0 skipped）" | `test_sanitized_release_export.py` 实跑；导出报告 pass 字段 | exit=0；0 failed / 0 skipped；`sanitized_release_export_pass=true` | 导出报告 + 重算流 | `test_sanitized_release_export.py`；日志 `PYTEST.log` |

## 3. 脱敏定义（唯一允许的内容改动）

- 仓库根前缀在运行时由 `str(REPO)` 得到（源码不出现宿主绝对路径字面量），字节替换为 `<REPO_ROOT>`。
- 只对 4 个文件生效：`issue856/stage2_metrics.py`(1)、`issue857/REPRODUCIBILITY_MANIFEST.json`(5)、`issue866/stage2_metrics.py`(1)、`issue868/REFERENCE_PROVENANCE_V23.json`(60)，合计 67 处。
- 替换后额外校验：两个 `.py` 成员可被 `ast.parse`，两个 `.json` 成员可被 `json.loads`；422 成员内 `<repo-root>` 字面残留为 0。
- 归档元数据与 #885 一致：PAX、路径排序、`mtime=0`、`uid=gid=0`、`uname=gname=""`、mode `0644`、gzip `level=9, mtime=0`。仅内存构建，不落盘。
- 原始归档流（未脱敏）仍必须重建为 `84a39626… / 2,522,123 B`；脱敏流是新对象，记录自身 sha256/bytes 与逐成员新 sha。

## 4. 合规模式

与 #892 `release_content_audit` 同一口径（也是本轮 67 处的计数口径）：
`/(home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+`；`AKIA[0-9A-Z]{16}`、`-----BEGIN [A-Z ]*PRIVATE KEY-----`、
`(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}`；
私网 IP `10/8`、`192.168/16`、`172.16/12`。成员名禁止绝对路径、`..`、`__pycache__`/`.pytest_cache`。

## 5. 影响分析与复用

- #892 的 30 套件与封印收据未失效；本轮只按 issue 要求复跑 `issue892` 自身（5 passed），另实跑导出器与 `test_sanitized_release_export.py`。
- 不重跑 #880/#884/#885 的构建器（其输出由 #892 封印；本轮只读它们的提交件与既有 `build_archive` 接口重建原始流）。
- 不改 `tools/`，无 MCP 重载；不训练，不使用 GPU。
