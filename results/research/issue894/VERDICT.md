# Issue #894 VERDICT — `SANITIZED_TARBALL_RESTORE_V23`

## 判定

**PASS。`SANITIZED_RESTORE_PASS = true`。** 严格禁训；未修改 `results/research/issue855..893/`
任何既有文件；未写任何二进制归档；新增仅 `results/research/issue894/`。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：只读复跑 `issue893/test_sanitized_release_export.py` → exit 0、**6 passed**；PDF `4c129a50…`、422 清单 `6bc8d285…`、原始流 `84a39626…`、脱敏流 `f5ea7a72…` 均不变 | `issue894_reverify` 段；`PYTEST_893_REVERIFY.log` |
| C2 | PASS：内存重建脱敏流 sha=`f5ea7a72…`/2,522,069 B；独立解包 **422/422** 成员；**418/422** 成员 sha 与 422 清单及工作树逐字节相等；成员名排序、元数据 mtime/uid/gid/uname/mode 全合规 | `SANITIZED_TARBALL_RESTORE_V23.json.restore` |
| C3 | PASS：4 个脱敏成员（issue856/857/866/868）解包内容 == 原文替换 `<REPO_ROOT>`，sha 与 #893 报告一致；两个 `.py` `ast.parse`、两个 `.json` `json.loads` 通过；绝对路径/密钥/私网 IP/根前缀残留均为 **0** | `restore.sanitized_*`、`compliance` |
| C4 | PASS：`issue855..893` **715 文件**快照 `changed_paths=[]`，树摘要 `2ae9f7dd…` 前后一致 | `snapshot` |
| C5 | PASS：`test_sanitized_tarball_restore.py` → **5 passed / 0 failed / 0 skipped**；报告 pass=true | `PYTEST.log` |

## 关键数字

- 脱敏流：`f5ea7a72…` / 2,522,069 B（内存重建与 #893 记录一致）。
- 解包：422 成员；418 原始哈希匹配；4 个脱敏成员语法与合规全通过。
- 合规：绝对路径 0、密钥 0、私网 IP 0、仓库根前缀残留 0。
- 快照：715 文件 / `2ae9f7dd…` 前后一致。

## 复核

- 测试现场再次重建脱敏流并独立解包，逐成员与清单/工作树比对，而不是只读报告数字。
- 测试现场重算 `issue855..893` 快照摘要并与报告比较；事后任何改动都会失败。
- 未训练、无 Stage 产物、无 GPU 使用。
