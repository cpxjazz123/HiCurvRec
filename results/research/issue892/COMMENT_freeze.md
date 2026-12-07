## 验收清单冻结（#892）

- Issue body sha256: `43392f600e1c12883746b9f367af4145a17277088247933521bb1c30703920ac`（`results/research/issue892/issue_body.md`，1646 bytes）。
- `INFRA_MODE = FROZEN`：issue 只给"零侵入既有资产"约束、无 Infra 新建/修复授权，故只在 `results/research/issue892/` 新增只读校验脚本与报告。
- **不需要训练**：issue 明确"严格禁训"（不启动 Stage1/2/3/4 训练或重放，不访问远程训练主机）。
- 机制修改范围 = 空（纯验证/封印）；不重跑其余 29 套件（`AE_MASTER_RUNNER_V23` 收据未失效），只复跑 `issue891` 自身。

清单 `C1..C5`（原文见 `results/research/issue892/CONTRACT.md`）：

| 编号 | 判据 | 阈值 |
|---|---|---|
| C1 | 只读复跑 `issue891/test_ae_master_runner.py`；`AE_MASTER_READY=true`；PDF / 422 摘要 / 归档流三哈希不变 | exit=0，`4 passed`；`4c129a50…` / `6bc8d285…` / `84a39626…` |
| C2 | 5 个构建器在 `issue892/_recompute/` 隔离重算；易变字段代入提交值后整文件逐字节相等 | 5/5 `byte_identical`，非易变差异 `[]` |
| C3 | 构建输出（JSON+MD）与归档成员名/元数据泄漏扫描 | 绝对路径/密钥/IP 命中 `[]` |
| C4 | `issue855..891` 前后全量快照 | `changed_paths=[]`，树摘要相等 |
| C5 | 新增只读 pytest 全绿 + `IDEMPOTENCY_SEAL_PASS=true` | 0 failed / 0 skipped |

易变字段仅限：`repo_sha`（#880/#884/#889/#890）、`generated_at`（#889/#890）、pytest 计时 `output_tail`（#889 selfcheck、#890 chain）；其余内容字段零容差。
