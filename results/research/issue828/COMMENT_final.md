## Issue #828 完成：graphm4 K_geo v20 全链 Stage2/3/4

**结论：PASS。** 2,372 / 24,772 hits（`R@10 = 0.09575327`，`NDCG@10 = 0.07229425`），
超过 `#495` 基线 `2,306` **+66**；`v20(m4) > 2,306` 故 **v20 达成五模体全部实跑兼容**。

### 锁定与流程

- 锁定实现 `94caa70ce9`（代码 `d63db08036`）；运行期零代码改动；`model/*.py` 4/4 逐字节一致，
  冻结目标 sha `7fbf2a33…`。
- Stage2 `stage2_0ea980d6231c447cbe76278d82c7367e`：4×L40S，world `4`、per-rank `1024`、
  global `4096`、1000/1000 epochs、seed 42，exit 0；SID `4982fe4a…`，
  L1/L2/L3 `0.974602/0.343882/0.036384`，occupancy `[252,256,256]`，
  `l1_hard_er=13.051929`，核权重 drift `0.0`（786,506 边）。
- C3 准入：`allow=true`，collision `0.036384 < 0.40`，quant `0.089173`（band 内），
  effective rank `8.123`（诊断警告）。
- Stage3 `Dec-07-2026_22-24-51`：4 卡 DDP、150/150 epochs、seed 42、beam 20、in-test trace，
  **`rank_mismatches=0`**；checkpoint `a40d50a1…`，archive binding `d8c4fa68…`。
- Stage4：`PASS`、`archive_ready=true`、`issues=[]`（`audit_20261207T113332Z.json`）。
- R2：**`r2:genrec/425/`**（53 files，账本更新）。

### C6 对照（同 24,772 行；行级互换见 `STAGE3_ANALYSIS.json`）

| 参照 | hits | Δ vs v20 | gained/lost |
|---|---:|---:|---:|
| **v20 m4** | **2,372** | — | — |
| #495 基线 | 2,306 | **+66 (PASS)** | 454/388 |
| #663 stage1 | 2,404 | −32 | 382/414 |
| v5 #754 | 2,368 | +4 | 431/427 |
| v11 #788 | 2,340 | +32 | 445/413 |
| #553 curvdiff | 2,313 | +59 | 462/403 |
| base_rq | 2,093 | +279 | 896/617 |
| R2 163 / R2 123 | 2,550 / 2,566 | −178 / −194 | — |

- 首失 L1/L2/L3/full：`12,419 / 7,964 / 1,308 / 709`；条件 `L2|L1 = 0.35530`、`L3|L2 = 0.70198`。
- 8 个参照代 hits 全部与存档一致、行集合全部对齐；NDCG@10 `0.072294`（#663 `0.072308`，v5 `0.071419`）。
- 独立重算：replay `hits10=2372`、四项指标 `<1e-10` 一致（`match=true`），SID-chain `PASS`。

### 五模体汇总

| 模体 | 机制 | hits | 基线 |
|---|---|---:|---:|
| graphwedge | v11 | 2,569 | 2,451 |
| **graphm4** | **v20** | **2,372** | 2,306 |
| graphm3 | v13 | 2,344 | 2,301 |
| graphrecip | v18 | 2,313 | 2,234 |
| graphffl | v18 | 2,306 | 2,279 |

v20(m4) 的 score 过渡取得 +66（基线）、+32（v11）、+4（v5），仍低于 #663 32 hits；
属正向但幅度有限的结果；单次运行、无调参/多 seed/消融。

### 证据

- `results/research/issue828/`：`VERDICT.md`、`REPORT.md`、`STAGE3_ANALYSIS.json`、
  `stage2_metrics.json`、`C4_EVIDENCE.json`、`REPLAY_REDUCTION.json`、`SID_CHAIN_CHECK.json`、`RUN_LOG.md`
- 规范 §63 记录：`results/stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/stage2_metrics/4982fe4a….json`
- 公共 Infra `path:sha256` 前后一致
- commit `c9ebefc9ab`

### 知识增量

H17 保持 `RESOLVED`；H18 `RESOLVED`（单次授权运行 2,372 > 2,306，+4 vs v5，−32 vs #663）。
