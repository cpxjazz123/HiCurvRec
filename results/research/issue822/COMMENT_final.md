## Issue #822 完成：graphffl K_geo v18 全链 Stage2/3/4

**门禁 PASS，但相对 graphffl 既有机制为中性结果。** 2,306 / 24,772 hits
（`R@10 = 0.09308897`，`NDCG@10 = 0.06982605`），超过冻结 `#700` 三代均值
`2,279.00` **+27**（PASS），并通过 `test_R@10 > 0.065`；但该结果落在 `#700` 自身
`2,206–2,324` 的重跑区间内，且比 `#774` v9（`2,437`）低 **131**。

### 锁定与流程

- 锁定实现 `5c49b1aa7d`（代码 `c0a6a67a7a`）；运行期零代码改动；`model/*.py` 4/4 逐字节一致，
  冻结目标 sha `218fe7c1…`。
- Stage2 `stage2_c4e58baa48ca4667ad2296d2e07b5380`：4×L40S，world `4`、per-rank `1024`、
  global `4096`、1000/1000 epochs、seed 42，exit 0；SID `be314234…`，
  L1/L2/L3 `0.974602/0.269099/0.023181`，occupancy `[252,256,256]`，
  `l1_hard_er=14.006158`，核权重 drift `0.0`（71,310 有向边）。
- C3 准入：`allow=true`，collision `0.023181 < 0.40`，quant `0.110971`（诊断警告），
  effective rank `7.784307`。
- Stage3 `Dec-07-2026_20-40-09`：4 卡 DDP、150/150 epochs、seed 42、beam 20、in-test trace，
  **`rank_mismatches=0`**；checkpoint `fe765977…`，archive binding `0d5d6bb6…`。
- Stage4：`PASS`、`archive_ready=true`、`issues=[]`（`audit_20261207T094906Z.json`）。
- R2：**`r2:genrec/422/`**（51 files，账本更新）。

### C6 对照（同 24,772 行；行级互换见 `STAGE3_ANALYSIS.json`）

| 参照 | hits | Δ vs v18 | gained/lost |
|---|---:|---:|---:|
| **v18 ffl** | **2,306** | — | — |
| #700 均值 | 2,279.00 | **+27 (PASS)** | — |
| #700 R1 / R2 / R3 | 2,307 / 2,206 / 2,324 | −1 / +100 / −18 | — |
| #683 stage1 | 2,321 | −15 | 448/463 |
| #774 v9 | 2,437 | −131 | 334/465 |
| base_rq | 2,093 | +213 | 834/621 |
| R2 163 / R2 123 | 2,550 / 2,566 | −244 / −260 | — |

- 首失 L1/L2/L3/full：`13,457 / 7,799 / 559 / 651`；条件 `L2|L1 = 0.31074`、`L3|L2 = 0.84101`。
- 9 个参照代 hits 全部与存档一致、行集合全部对齐；NDCG@10 `0.069826` 位于 #700 R1/R3 之间，
  低于 #774 `0.073420`。
- 独立重算：replay `hits10=2306`、四项指标 `<1e-10` 一致（`match=true`），SID-chain `PASS`。

### 五模体统一汇总

| 模体 | 机制 | hits |
|---|---|---:|
| graphwedge | v11 | 2,569 |
| graphm4 | v11 | 2,340 |
| graphm3 | v13 | 2,344 |
| graphrecip | v18 | 2,313 |
| **graphffl** | **v18** | **2,306** |

graphffl 是唯一 v18 未超过其既有最佳的模体（#774 `2,437`）。机制签名：L3 首失极低
（559，接近 v9 的 497，远低于 #700 的 1,099–1,196）、`L3|L2=0.841`，但 `L2|L1=0.3107`
为全表最低；核函数低端展宽（min `0.687` vs v9 `0.820`）未转化为 recall。

### 证据

- `results/research/issue822/`：`VERDICT.md`、`REPORT.md`、`STAGE3_ANALYSIS.json`、
  `stage2_metrics.json`、`C4_EVIDENCE.json`、`REPLAY_REDUCTION.json`、`SID_CHAIN_CHECK.json`、`RUN_LOG.md`
- 规范 §63 记录：`results/stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq/stage2_metrics/be314234….json`
- 公共 Infra `path:sha256` 前后一致（`INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`）
- commit `df3b90f93c`

### 知识增量

H11 `REFUTED`（v18 未达到 v9 水平）；H12 `RESOLVED`（门禁 PASS，五模体汇总完成）。
graphffl 的剩余差距指向 v18 平衡幅值映射在该有向模体上的低端展宽，而非 SID 链
（L3 链显著更强），下一轮应针对 `L2|L1` 条件存活与幅值映射设计。
