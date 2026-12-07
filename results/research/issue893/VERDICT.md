# Issue #893 VERDICT — `SANITIZED_RELEASE_EXPORT_V23`

## 判定

**PASS。`sanitized_release_export_pass = true`。** 严格禁训；未修改 `results/research/issue855..892/`
任何既有文件；未向仓库写入任何 `.tar/.tar.gz/.tgz`；新增仅 `results/research/issue893/`。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：只读复跑 `issue892/test_idempotency_seal.py` → exit 0、**5 passed**；`IDEMPOTENCY_SEAL_PASS=true`；PDF `4c129a50…`、422 清单 `6bc8d285…`、原始归档流 `84a39626…` 不变 | `PYTEST_892_REVERIFY.log`；`SANITIZED_RELEASE_EXPORT_V23.json.issue892_reverify` |
| C2 | PASS：纯内存脱敏，仅 4 文件 **67 处**根前缀替换为 `<REPO_ROOT>`；**418/422** 成员逐字节不变；同一清单两次构建 SHA-256 完全一致 | `sanitization`、`members`、`archive` |
| C3 | PASS：脱敏流 422 成员全量扫描 — 绝对路径 **0** / 密钥 **0** / 私网 IP **0** / 根前缀残留 **0**；成员名违规 `[]` | `compliance` |
| C4 | PASS：`issue855..892` **699 文件**快照 `changed_paths=[]`，树摘要 `8f9c3671…` 前后一致 | `snapshot` |
| C5 | PASS：`test_sanitized_release_export.py` → **6 passed / 0 failed / 0 skipped**；报告 pass=true | `PYTEST.log` |

## 脱敏数字

| 文件 | 替换次数 | 原 sha256 | 脱敏后 sha256 |
|---|---:|---|---|
| `issue856/stage2_metrics.py` | 1 | 既有清单值 | `65f0e552…` |
| `issue857/REPRODUCIBILITY_MANIFEST.json` | 5 | 既有清单值 | `65b8456e…` |
| `issue866/stage2_metrics.py` | 1 | 既有清单值 | `12127161…` |
| `issue868/REFERENCE_PROVENANCE_V23.json` | 60 | 既有清单值 | `7342ec67…` |

- 原始流：`84a39626…` / 2,522,123 B（未变）。
- 脱敏流：`f5ea7a72…` / 2,522,069 B；`second_build_sha256` 相同；`tarball_written=false`。
- 脱敏后 422 成员树摘要（新 sha 重算）：`cc024e08…`。
- 两个 `.py` 成员替换后 `ast.parse` 通过；两个 `.json` 成员 `json.loads` 通过。

## 合规口径

与 #892 `release_content_audit` 完全一致（也是 67 处的计数口径）：
`/(home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+`、AKIA/私钥/凭据赋值、私网 IP。
脱敏后对 **全部 422 成员**（含二进制成员，按 UTF-8 replace 解码）扫描，四项均为 0。

## 复核

- 导出器与测试各自独立实现前缀检测、构建、restore 与扫描；测试现场重建脱敏流两次并与报告 sha 对比，
  逐成员核对 418 不变 / 4 变化，且对 4 个文件验证 `sanitized == original.replace(root, "<REPO_ROOT>")`。
- 测试现场重算 `issue855..892` 快照摘要并与封印值比较；事后任何改动都会失败。
- 未训练、无 Stage 产物、无 GPU 使用。
