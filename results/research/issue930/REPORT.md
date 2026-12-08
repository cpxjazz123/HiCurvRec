# Issue #930 REPORT — graphm4 K_geo v29 单卡完整运行

## 身份

| 项 | 值 |
|---|---|
| Issue | #930(body sha `4d15d2e3…`) |
| 锁定实施 | `0ac08e98c63b` |
| Stage2 run | `stage2_e8548adc6260425a90e731a8827f3bcf` |
| 机制树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v29_rq` |
| Stage3 generation | `Dec-08-2026_20-45-52` |
| 单卡 | `world_size=1`,micro-batch 1024,accum 4,global **4096**,seed 42 |

## Stage2(1000 epochs,单卡)

- SID `ae5d20f5…`;碰撞 `0.974602 / 0.360411 / 0.044447`;L1 unique `252`;
  占用 `252 / 255 / 256`;`l1_hard_er=13.824742`。
- `entropy_bits` `7.586619 / 12.305480 / 13.175240`;
  `conditional_log_enrichment_bits=1.964462`;`l3_refinement_gain_bits=0.869760`。
- 核权 `0.846633/1.000000/1.156954/1.008172`,范围 `1.3665×`,`K<1=0.5`;
  caps `1.287280/1.430920`。
- 容量守卫:`L1_norm=0.015625 < 0.5`,`L1_unique=252 ≥ 128` → **OK**,
  `counts_for_mechanism=true`。
- SID 准入 `allow=true`:L3 `0.0444<0.4`,quant `0.0792`,effective rank `7.75`(无 warning)。

## Stage3(150 epochs,单卡,beam 20)

| 指标 | 值 |
|---|---|
| `test_recall@10` / hits | `0.0783142` / **1,940**(n=24,772) |
| `test_recall@5` | `0.0656790` |
| `test_ndcg@10` | `0.0609806` |
| `stage3_checkpoint_sha256` | `2f4f3d77fce36827118b374980fd9c2a9ad4e187555cb20a18873b45e63bf4a4` |
| `archive_binding_sha256` | `8c6075dec408acaa6c50483118e3475b578db75644a441286f58d71389def4ea` |
| trace `rank_mismatches` | `0` |
| 首失 L1 / L2 / L3 / full | `14,666 / 6,800 / 848 / 518` |
| 条件 `L2\|L1` / `L3\|L2` | `0.327132 / 0.743497` |
| 零命中占比 L1/L2/L3/full | `0.592039 / 0.866543 / 0.900775 / 0.921686` |
| `er` | `13.824742` |

## 配对与对照(同 24,772 行)

| 参照 | 参照 hits | 差值 | gained / lost |
|---|---|---|---|
| baseline_ref(graphm4) | 2,306 | **−366**(−1.477 pp) | 557 / 923 |
| v20 `#828` | 2,372 | −432(−1.744 pp) | 538 / 970 |
| `#663` | 2,404 | −464 | 无存量 trace,仅总数 |
| v28 m4 `#928` | 1,824 | **+116**(+0.468 pp) | 654 / 538 |
| `base_rq` | 2,093 | −153(−0.618 pp) | 590 / 743 |
| R2 163 | 2,550 | −610(−2.462 pp) | 462 / 1,072 |
| R2 123 | 2,566 | −626(−2.527 pp) | 444 / 1,070 |

## Stage4 / R2

- Stage4:`verdict=PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T101331Z.json`)。
- R2:`r2:genrec/450/`(57 个文件),逐文件 SHA 见 `r2_ledger.json` 450 条目。

## 判定

容量守卫 **OK**;`1,940` 比 v28 m4 高 `+116`(gain-adaptive caps 方向有效),
但仍 `≤2,372`,按 Issue 规则为**负结果/无提升**,下一步继续分析 m4 的核强度。

## 流程缺陷

D2:`completion_receipt.world_size=4` vs trainer 权威记录 `world_size=1`(仅报告字段)。
