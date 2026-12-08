# Issue #928 REPORT — graphm4 K_geo v28 单卡完整运行

## 身份

| 项 | 值 |
|---|---|
| Issue | #928(body sha `306dff1b…`) |
| 锁定候选 | `0f5fd134d3`;守卫/验证 `f23e049ca390` |
| Stage2 run | `stage2_27f7be7865c343f4bcc3ca7acb4c777f` |
| 机制树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq` |
| Stage3 generation | `Dec-08-2026_19-53-05` |
| 单卡 | `world_size=1`,micro-batch 1024,accum 4,global **4096**,seed 42 |

## Stage2(1000 epochs,单卡)

- SID `4a9fe8ba…`;checkpoint sha `6743387e…`(Stage3 记录)。
- 碰撞 `0.974904 / 0.357085 / 0.042834`;L1 unique `249`;占用 `249 / 255 / 256`;
  `l1_hard_er=15.295284`。
- `entropy_bits` `7.592156 / 12.312512 / 13.178642`;
  `conditional_log_enrichment_bits=2.429331`;`l3_refinement_gain_bits=0.866130`。
- 核权 `0.792879/1.000000/1.252257/1.015103`,范围 `1.579×`,`K<1=0.5`;
  curvatures 全正,`negative_mass=0`。
- **容量守卫:`L1_norm=0.02734 < 0.5`、`L1_unique=249 ≥ 128` → OK,
  `counts_for_mechanism=true`。**
- SID 准入 `allow=true`:L3 `0.0428<0.4`,quant `0.0786`,effective rank `7.95`(无 warning)。

## Stage3(150 epochs,单卡,beam 20)

| 指标 | 值 |
|---|---|
| `test_recall@10` / hits | `0.0736315` / **1,824**(n=24,772) |
| `test_recall@5` | `0.0623284` |
| `test_ndcg@10` | `0.0576948` |
| `stage3_checkpoint_sha256` | `6743387ec80fdd42827cd50c982762aa105c30add0146e61b4c80a86a343dbdb` |
| `archive_binding_sha256` | `676d46c97af70b5b3470d296024ad1270d49895f1c1b53f67c14d3eb4952716b` |
| trace `rank_mismatches` | `0` |
| 首失 L1 / L2 / L3 / full | `15,064 / 6,706 / 701 / 477` |
| 条件 `L2\|L1` / `L3\|L2` | `0.309230 / 0.766489` |
| 零命中占比 L1/L2/L3/full | `0.608106 / 0.878815 / 0.907113 / 0.926368` |
| `er` | `15.295284` |

## 配对与对照(同 24,772 行)

| 参照 | 参照 hits | 差值 | gained / lost |
|---|---|---|---|
| baseline_ref(graphm4) | 2,306 | **−482**(−1.946 pp) | 489 / 971 |
| v20 `#828` | 2,372 | −548(−2.212 pp) | 474 / 1,022 |
| `#663` | 2,404 | −580 | 无存量 trace,仅总数 |
| `base_rq` | 2,093 | −269(−1.086 pp) | 514 / 783 |
| R2 163 | 2,550 | −726(−2.931 pp) | 423 / 1,149 |
| R2 123 | 2,566 | −742(−2.995 pp) | 433 / 1,175 |

## Stage4 / R2

- Stage4:`verdict=PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T091933Z.json`)。
- R2:`r2:genrec/448/`(58 个文件),逐文件 SHA 见 `r2_ledger.json` 448 条目。

## 判定

容量守卫 **OK**,但 `1,824 ≤ 2,372`:按 Issue 规则为**负结果/无提升**,
下一步分析 graphm4 的 v28 迁移问题;不记为迁移成功。

## 流程缺陷

D2:`completion_receipt.world_size=4` vs trainer 权威记录 `world_size=1`
(仅报告字段;global batch 4096 正确;未重跑)。
