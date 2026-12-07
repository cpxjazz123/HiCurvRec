# Issue #892 CONTRACT — 全系列幂等性封印与 issue891 复验归档（AE_IDEMPOTENCY_SEAL_V23）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #892 |
| 标题 | 【图结构监督迭代】全系列幂等性封印与 issue891 复验归档（禁训）：校验核心构建器幂等与 issue855..891 零篡改（AE_IDEMPOTENCY_SEAL_V23） |
| 正文 sha256 | `43392f600e1c12883746b9f367af4145a17277088247933521bb1c30703920ac` |
| `issue_body.md` | `results/research/issue892/issue_body.md`（1646 bytes） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. INFRA_MODE 与训练判定

- **INFRA_MODE = FROZEN**。Issue 只给出隔离与禁改约束，没有"允许新建/修复 Infra"的授权句：
  - "**零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..891/` 下既有文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。"
  - 因此本轮只新增 `results/research/issue892/` 下的只读校验脚本、临时重算目录与报告；不改 `tools/`、不改任何既有产物。
- **本轮不需要训练**，且 issue 明确"**严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机"。
- **本轮机制修改范围 = 空**（纯验证/封印任务）。不重跑 30 套件中的 29 套（其收据与 `AE_MASTER_RUNNER_V23.json` 未失效）；只按 issue 要求复跑 `issue891` 自身这一套。

## 2. 验收清单（逐条冻结）

| 编号 | 原文要求 | 判据（机械可复算） | 阈值 | 数据 | 口径 / 输出 |
|---|---|---|---|---|---|
| C1 | "只读复跑 `results/research/issue891/test_ae_master_runner.py`（4 passed），确认提交后 `AE_MASTER_READY = true`、PDF `4c129a50…`、422 文件摘要 `6bc8d285…` 与归档流 `84a39626…` 保持逐字节不变" | `python3 -m pytest -q -p no:cacheprovider results/research/issue891/test_ae_master_runner.py`；`AE_MASTER_RUNNER_V23.json` 的 `ae_master_ready`、`invariants.*` | exit=0 且 `4 passed`；ready=true；三哈希逐字符等于 `4c129a50…` / `6bc8d285…` / `84a39626…` | 工作树 HEAD；`issue891/AE_MASTER_RUNNER_V23.json`；`issue884/RELEASE_MANIFEST_V23_FINAL.json` 的 422 entries；`issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` | 封印脚本在 `results/research/issue892/` 内执行；日志 `PYTEST_891_REVERIFY.log`；结论写入 `AE_IDEMPOTENCY_SEAL_V23.json.issue891_reverify` |
| C2 | "在内存或隔离临时上下文中联合校验核心构建输出（379 清单、422 清单、422 `tar.gz` 归档流、`ENV_REPRO_SPEC_V23`、`AE_SUITE_CATALOG_V23`）的确定性重算与提交文件逐字节一致" | 把 5 个构建器的 `OUT` 重定向到 `issue892/_recompute/` 后重跑 `main()`，与提交件比较：易变字段代入提交值后**整文件逐字节相等**，且非易变字段差异为 `[]` | 5/5 `byte_identical=true`；`non_volatile_differences=[]`；379/422/归档 sha 与 C1 一致 | 提交件：`issue880/RELEASE_MANIFEST_V23.json`、`issue884/RELEASE_MANIFEST_V23_FINAL.json`、`issue885/RELEASE_TARBALL_CHECK_FINAL.json`、`issue889/ENV_REPRO_SPEC_V23.json`、`issue890/AE_SUITE_CATALOG_V23.json` | 重算只在 `issue892/_recompute/` 落盘；逐个记录 committed/recomputed sha256；结果写入 `AE_IDEMPOTENCY_SEAL_V23.json.builders` |
| C3 | "零漂移、零绝对路径/密钥/IP 泄露" | 对 5 个构建输出（JSON+伴随 MD）与归档流成员名/元数据扫描绝对路径、密钥、私网 IP、通用 IPv4；扫描命中数 | 构建输出命中 `[]`；归档成员名违规 `[]`；冻结发布内容中的既有绝对路径单独列出（相对路径，不含泄漏文本） | 上述 5 个 ARTIFACT + 422 成员归档流 | 扫描器与模式写入 seal JSON；归档内容审计写入 `release_content_audit`（分类：冻结发布内容既有项，本轮禁止修改） |
| C4 | "核验 `issue855..891` 前后全量文件快照 `changed_paths = []`" | 封印前后各做一次快照（排除 `__pycache__`/`.pytest_cache`，与 #889/#890/#891 同口径），逐文件 sha256 比较；树摘要 | `changed_paths=[]`；`tree_digest_before==tree_digest_after`；文件数一致 | `results/research/issue855..891/**` | 快照在封印进程内存中；结果写入 `AE_IDEMPOTENCY_SEAL_V23.json.snapshot` |
| C5 | "产出 `AE_IDEMPOTENCY_SEAL_V23.json`、`VERDICT.md` 与只读 `pytest` 单测（`IDEMPOTENCY_SEAL_PASS = true`）；新增 `pytest` 只读测试全绿（0 failed / 0 skipped）" | `test_idempotency_seal.py` 实跑；seal JSON 的 `idempotency_seal_pass` | exit=0；0 failed / 0 skipped；pass=true | seal JSON、重算件、提交件 | `results/research/issue892/test_idempotency_seal.py`；日志 `PYTEST.log` |

## 3. 易变字段（唯一允许的差异）

重算与提交件之间只允许下列字段不同；比较时把提交值代回重算件后做**整文件逐字节**比较，其余任何差异即 FAIL：

| 构建器 | 易变字段 | 原因 |
|---|---|---|
| #880 379 清单 | `repo_sha` | 记录构建时的 HEAD，提交后必然变化 |
| #884 422 清单 | `repo_sha` | 同上 |
| #885 归档流 | 无 | 归档字节、manifest sha、restore 结果全部确定性 |
| #889 ENV spec | `generated_at`、`repo_sha`、`issue888_selfcheck.output_tail` | 时间戳、HEAD、pytest 计时行 |
| #890 目录 | `generated_at`、`repo_sha`、`chain[*].output_tail` | 时间戳、HEAD、4 个子套件的计时行 |

内容字段（entries、digest、counts、scope、upstream、files、imports、dependencies、versions、latex、suites、totals、invariants、tamper.changed_paths 等）全部逐字节比较，不设容差。

## 4. 泄漏扫描定义（C3 口径）

- 目标：5 个构建输出的 JSON + 伴随 MD（`RELEASE_MANIFEST_V23.md`、`ARTIFACT_FINAL_INDEX.md`、`REPRO_PLAYBOOK_V23.md`、`AE_ONE_CLICK_HANDOFF_V23.md`），外加归档流的 422 个成员名/元数据；seal 自身文件也自检。
- 模式：绝对路径 `/(home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/…`；`AKIA…`、私钥头、`api_key|secret|token|password` 赋值；私网 IP（10/8、192.168/16、172.16/12）；构建输出另加通用 IPv4。
- 归档流"作为构建输出"的泄漏面是成员名/元数据与压缩字节（无文本）；成员**内容**是冻结发布语料，其身份由 422 清单哈希锁定，不在本轮重算范围内。内容审计单独记录，若存在既有绝对路径则只记相对路径与计数（不复制泄漏文本），并注明属本轮禁止修改的冻结内容。
- seal JSON 自身写入前用同一模式自检；命中即 `idempotency_seal_pass=false`。

## 5. 影响分析与复用

- 自 #891 提交（`c13d64b4e5`）以来，新增单元只有 `issue891` 自身；其余 29 套件与 5 个构建器的输入（issue855..890 文件、五棵 motif 树）未变化，其 #891 收据仍有效，不重跑。
- 本轮实跑：`issue891` 单套件（issue 明令）、5 个构建器的隔离重算、封印脚本与 `test_idempotency_seal.py`。
- 不改 `tools/`，不触发 MCP 重载；不训练，不使用 GPU。
