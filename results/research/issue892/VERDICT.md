# Issue #892 VERDICT — `AE_IDEMPOTENCY_SEAL_V23`

## 判定

**PASS。`IDEMPOTENCY_SEAL_PASS = true`。** 本轮严格禁训，未启动任何 Stage1/2/3/4 训练或重放；
未修改 `results/research/issue855..891/` 下任何文件，也未修改模型代码。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：只读复跑 `issue891/test_ae_master_runner.py` → exit 0、`4 passed`；`AE_MASTER_READY=true`；30 suites / 120 tests / 120 passed；PDF `4c129a50…`、422 摘要 `6bc8d285…`、归档流 `84a39626…` 逐字节不变 | `PYTEST_891_REVERIFY.log`；`AE_IDEMPOTENCY_SEAL_V23.json.issue891_reverify` |
| C2 | PASS：5/5 构建器隔离重算与提交件逐字节一致（易变字段代入提交值后整文件相等，非易变差异 `[]`） | `_recompute/` 5 个 JSON；`builders.*.normalized_sha256 == committed_sha256` |
| C3 | PASS：14 个构建输出扫描零命中；归档 422 成员名/元数据零违规；密钥 0、私网 IP 0 | `leak_scan`、`release_content_audit` |
| C4 | PASS：`issue855..891` 678 文件快照前后 `changed_paths=[]`，树摘要 `d4a86749…` 不变 | `snapshot` |
| C5 | PASS：`test_idempotency_seal.py` 5 passed / 0 failed / 0 skipped；seal pass=true | `PYTEST.log` |

## 幂等性数字

| 构建器 | 文件 | 提交件 sha256（=归一化后） | 原始重算 sha256 | 结论 |
|---|---:|---|---|---|
| #880 379 清单 | 379 / 6,510,070 B / digest `b09723bb…` | `08026859…` | `ba4fbef5…` | 仅 `repo_sha` 变 |
| #884 422 清单 | 422 / 6,718,682 B / digest `6bc8d285…` | `8c298dc5…` | `ea92c778…` | 仅 `repo_sha` 变 |
| #885 归档流 | 2,522,123 B / sha `84a39626…` / restore 422 / `DETERMINISTIC_MATCH` | `f78100d0…` | `f78100d0…` | 完全一致（无易变字段） |
| #889 ENV spec | ready=true；104/28/42；snapshot 576 | `0815a890…` | `2bd78c15…` | 仅时间戳/HEAD/计时行变 |
| #890 目录 | ready=true；29 suites / 116 tests；snapshot 590 | `723b81e8…` | `3e2b0209…` | 仅时间戳/HEAD/计时行变 |

易变字段（唯一允许差异）：`repo_sha`（四个构建器）、`generated_at`（#889/#890）、
`issue888_selfcheck.output_tail`（#889）、`chain[*].output_tail`（#890）。其余字段零容差。

## 泄漏审计

- 构建输出 14 个目标（5 JSON × 提交/重算 + 4 个伴随 MD）：绝对路径、密钥、私网 IP、通用 IPv4 命中均为 0。
- 归档流：422 成员名无绝对路径/`..`/缓存目录；`mtime=0`、`uid=gid=0`、`uname=gname=""`、mode 0644。
- 冻结发布内容（422 成员中 `.py/.md/.json/.tex`）审计：密钥 0、私网 IP 0；**存在 4 个既有本地绝对路径文件**
  （`issue856/stage2_metrics.py` ×1、`issue857/REPRODUCIBILITY_MANIFEST.json` ×5、`issue866/stage2_metrics.py` ×1、
  `issue868/REFERENCE_PROVENANCE_V23.json` ×60 处）。它们属 **本 issue 明令禁止修改的冻结发布内容**，
  不是构建器生成物，不影响构建输出的确定性；已在 seal JSON 按相对路径登记（不复制泄漏文本），
  供 owner 后续决定是否在允许改动的轮次清理。

## 复核

- seal 脚本与测试各自独立实现快照、归一化与差异比较；测试还现场重跑了 #880/#884/#885 的构建路径
  （entries/digest/archive sha/restore 全部一致），而不是只信 seal 记录。
- 测试现场重算当前 678 文件快照摘要并与封印值比较；任何事后改动 `issue855..891` 都会使其失败。
- 未训练，无 Stage 产物、无 GPU 使用。
