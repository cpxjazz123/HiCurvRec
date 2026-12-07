# Issue #892 REPORT — 全系列幂等性封印与 issue891 复验（禁训）

## 1. 方法

`seal_idempotency.py` 在单进程内完成五步：

1. 对 `results/research/issue855..891/**` 做 sha256 快照（排除 `__pycache__` / `.pytest_cache`，与 #889/#890/#891 同口径）。
2. 只读复跑 `results/research/issue891/test_ae_master_runner.py`，日志落 `PYTEST_891_REVERIFY.log`。
3. 把 #880/#884/#885/#889/#890 五个构建器的模块级 `OUT` 重定向到 `issue892/_recompute/` 后重跑 `main()`；
   子进程统一 `PYTHONDONTWRITEBYTECODE=1`、`PYTEST_ADDOPTS=-p no:cacheprovider`，避免写入冻结目录。
4. 与提交件比较：把易变字段（`repo_sha`、`generated_at`、两处 pytest `output_tail`）代入提交值后，
   要求**整文件逐字节相等**；同时输出非易变字段差异列表（必须为空）。另做泄漏扫描与归档成员审计。
5. 再快照，比较前后逐文件 sha256 与树摘要，要求 `changed_paths=[]`。

比较口径与易变字段在 `CONTRACT.md` §3 冻结；脚本不使用任何训练/Stage 入口。

## 2. 结果

- C1：`4 passed`（exit 0）；`AE_MASTER_READY=true`；30/120/120；三不变量不变。
- C2：5/5 `byte_identical=true`，`non_volatile_differences=[]`；
  379/422 清单、归档流 `2,522,123 B / 84a39626…`、ENV spec、目录全部与提交件一致。
- C3：14 个构建输出零泄漏命中；归档 422 成员名/元数据零违规；密钥/私网 IP 0。
- C4：678 文件快照 `changed_paths=[]`，`tree_digest_before == tree_digest_after == d4a86749…`。
- C5：`pytest test_idempotency_seal.py` → **5 passed, 0 failed, 0 skipped**；`IDEMPOTENCY_SEAL_PASS=true`。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3 results/research/issue892/seal_idempotency.py` | pass=true | 30.56 s |
| `python3 -m pytest results/research/issue892/test_idempotency_seal.py -q -p no:cacheprovider` | 5 passed | 3.92 s |

（红阶段：封印文件缺失导致 collection error，0.14 s，见 `PYTEST_RED.log`。）

## 4. 证据文件

- `AE_IDEMPOTENCY_SEAL_V23.json`：快照、C1 复跑、5 个构建器的 committed/recomputed/归一化 sha256、
  泄漏扫描、归档审计、`idempotency_seal_pass=true`。
- `_recompute/`：5 个隔离重算 JSON（#880/#884/#885/#889/#890）。
- `test_idempotency_seal.py` + `PYTEST.log`：只读自测（含现场重建 #880/#884/#885 与当前快照复核）。
- `SEAL.log`、`PYTEST_891_REVERIFY.log`、`RUN_LOG.md`、`VERDICT.md`。

## 5. 边界

- 未训练、未使用 GPU、未改 `tools/`（无 MCP 重载）。
- 冻结发布内容中 4 个既有本地绝对路径文件已登记，本轮禁止修改，不纳入构建输出泄漏判定（见 VERDICT）。
