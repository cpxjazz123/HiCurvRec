## Issue #818 完成：K_geo v18（graphrecip）Stage2/3/4 全链

**结论：PASS。** 2,313 / 24,772 hits（`test_R@10 = 0.09337155`，`NDCG@10 = 0.06865492`），
超过冻结 `#719` 参考均值 `2,234.33` **+78.67**，并超过 `test_R@10 > 0.065` 采纳线；
v17 的 `-114` 损失被完全恢复并反超（`+193`）。

### 锁定与流程

- 锁定实现 `c6efe6e8d4`（代码 `7c4aff4745`），运行期间零代码改动；`model/*.py` 4/4 与复制源逐字节一致，
  冻结目标 sha `76d36667…`。
- Stage2 `stage2_2c13c84902024a6c83c6236c55fb1887`：4×L40S，`world=4`、per-rank `1024`、global `4096`、
  1000/1000 epochs、seed 42，exit 0；SID `fc7b215c…`，L1/L2/L3 `0.975106/0.379863/0.046664`，
  occupancy `[247,256,256]`，`l1_hard_er=18.528591`，核权重审计 **drift `0.0`**。
- C3 准入：`allow=true`，collision `0.046664 < 0.40`，quant `0.078429`，effective rank `6.598623`，warnings `[]`。
- Stage3 `Dec-07-2026_19-47-49`：4 卡 DDP、per-rank `1024`、global `4096`、150/150 epochs、seed 42、beam 20，
  in-test trace，**`rank_mismatches=0`**；checkpoint sha `91079668…`，archive binding `e6bfb9de…`。
- Stage4：`PASS`、`archive_ready=true`、`issues=[]`（`audit_20261207T085801Z.json`）。
- R2：**`r2:genrec/421/`**（52 files，账本更新）。

### C6 对照（同 24,772 行；行级互换见 `STAGE3_ANALYSIS.json`）

| 参照 | hits | Δ vs v18 | gained/lost |
|---|---:|---:|---:|
| **v18** | **2,313** | — | — |
| #719 均值 | 2,234.33 | **+78.67** | — |
| #729 | 2,282 | +31 | 390/359 |
| v9 #772 | 2,266 | +47 | 372/325 |
| v17 #812 | 2,120 | +193 | 476/283 |
| v16 #809 | 2,234 | +79 | 378/299 |
| v15 #806 | 2,165 | +148 | 451/303 |
| v14 #803 | 2,191 | +122 | 462/340 |
| v13 #800 | 2,186 | +127 | 430/303 |
| base_rq | 2,093 | +220 | 842/622 |
| R2 163 | 2,550 | −237 | 351/588 |
| R2 123 | 2,566 | −253 | 592/845 |

- 首失 L1/L2/L3/full：`12,530 / 7,732 / 1,436 / 761`；条件 `L2|L1 = 0.36840`、`L3|L2 = 0.68160`。
- 独立重算：`replay_reduction.py` 复算 `hits10=2313` 且四项指标 `<1e-10` 一致（`match=true`），
  SID-chain 对照 §63 记录 `PASS`；15 个参照代的 hits 全部与存档值一致、行集合全部对齐。

### 证据

- `results/research/issue818/`：`VERDICT.md`、`REPORT.md`、`STAGE3_ANALYSIS.json`、`stage2_metrics.json`、
  `C4_EVIDENCE.json`、`REPLAY_REDUCTION.json`、`SID_CHAIN_CHECK.json`、`RUN_LOG.md`
- 规范 §63 记录：`results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/stage2_metrics/fc7b215c….json`
- 公共 Infra `path:sha256` 前后一致（`INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`）
- commit `06ae567e2f`

### 知识增量

H7 `RESOLVED`（恢复 `0.5·s_global` 后 v17 损失恢复并反超 v16/v9）；H8 `SUPPORTED`
（去掉 v16 残余 7.5% 混合再增益 +79/+47，但单次授权运行且 #719 三代跨度 2,104–2,372，不分离 run variance）；
H9 `UNTESTED`（距 R2 163/123 仍差 237/253，剩余差距指向 reciprocal-only 目标族而非权重调度）。
