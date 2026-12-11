## 验收清单冻结与执行决定

- issue body sha256: `aaea24467f266f6168c8d599de9ab94102d5fed86e63ed94f1569cc1c7dbc0d6`
- INFRA_MODE: `FROZEN`（issue 未授权修改公共 Infra；候选树锁定 `25943592f`）
- 需要训练：是。验收指标是新的 Stage3 hits@10，无法从旧产物复算。
- 候选：`stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq`
- 单卡 A100；Stage2 单卡 micro 1024 × accumulation 4；Stage3 单卡 per-rank 1024。
- 预跑：先手动执行 2×10 determinism probe 与 2×520 graph-regime probe，再走正式 Stage2。
- 当前正式启动路径是 `1913f6f47`（owner 已移除 MCP smoke/gate）；因此 #1056 的 `anticollapse` admission 缺口不在当前启动路径上，作为 stale pre-blocker 记录，不修改公共 Infra、不伪造 admission。

证据：`results/research/issue1059/{RUN_LOG.md,CONTRACT.md,DIAGNOSIS.md,HYPOTHESES.json,PROGRESS.json}`、`infra_baseline.sha256`、`tree_sha256.txt`。
