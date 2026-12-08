# Issue #925 REPORT — K_geo v35 单卡完整运行(含 L1 守卫)

## 身份

| 项 | 值 |
|---|---|
| Issue | #925(body sha `f4406a1b…`) |
| 锁定实施 SHA | `f300cdbc1b33`;累积 plumbing 待记 |
| Stage2 run | `stage2_3acc6750bc3543ae8ad4a98787f2dfeb` |
| 机制树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v35_rq` |
| Stage3 variant | `TIGER_2018_graphwedge_geokernel_v35_rq`,generation `Dec-08-2026_18-58-31` |
| 单卡 | `world_size=1`,micro-batch 1024,accum 4,global **4096**,seed 42 |

## Stage2(1000 epochs,单卡)

- SID `c7e87bb2fe793a32f2cb6a5deff4e411e3f6b9f87cccf094328fd1aee9ae0308`;
  checkpoint sha `b8195d01…`。
- 碰撞 **`0.975005 / 0.314957 / 0.033259`**;占用 `248 / 255 / 256`;
  `l1_hard_er=17.071158`;`entropy_bits` `7.595096 / 12.460556 / 13.200172`。
- P/N:`l1_positive_hit_rate=0.100557`,`l1_negative_hit_probability=0.005890`;
  `conditional_log_enrichment_bits=2.306770`;`l3_refinement_gain_bits=0.739615`。
- 核权:`K` min/q25/q50/q75/max/mean `0.58617 / 1.60799 / 1.65089 / 1.67865 /
  1.70413 / 1.62244`;范围 `2.907×`;`K<1` 占比 `0.01304`(3,008 边)。
- SID 准入 `allow=true`:L3 `0.0333<0.4`,quant `0.0991`(band `0.035–0.100`),
  effective rank `8.07`(warning)。

## L1 守卫判定:COLLAPSE(按字面),不计入机制结果

- `L1_collision = 0.975005 > 0.5` → `COLLAPSE` / `counts_for_mechanism=false`。
- **但该值是容量下限:** `1 − 248/9922 = 0.975005`;健康 v28(#901,2,573)的 L1 为
  `0.975207 = 1 − 246/9922`,同样 >0.5。守卫阈值 0.5 对 256 码 / 9,922 商品是**容量盲**的,
  会把健康基线也标成 collapse。该 COLLAPSE 不是“v35 坍缩到单一 L1 码”的证据(D1)。
- 按 Issue 字面规则:记录 collapse,不进入机制判定;Stage3 已跑完仅作记录。

## Stage3(150 epochs,单卡,beam 20;记录用途)

| 指标 | 值 |
|---|---|
| `test_recall@10` / hits | `0.0769013` / **1,905**(n=24,772) |
| `test_recall@5` | `0.0629743` |
| `test_ndcg@10` | `0.0590419` |
| `stage3_checkpoint_sha256` | `3bc68a976ee73efbf05d33edff7ac924840063f191919e365aa5873739b37468` |
| `archive_binding_sha256` | `69b3c8ba803f784b4fce2b4d79b31f63d93dcc10da96610c085428e2bd5eb6f6` |
| trace `rank_mismatches` | `0` |
| 首失 L1 / L2 / L3 / full | `14,851 / 6,851 / 665 / 500` |
| 条件 `L2\|L1` / `L3\|L2` | `0.309445 / 0.783388` |
| 零命中占比 L1/L2/L3/full | `0.599508 / 0.876070 / 0.902915 / 0.923099` |
| `er` | `17.071158` |

## 配对与对照(同 24,772 行)

| 参照 | 参照 hits | 差值 | gained / lost |
|---|---|---|---|
| baseline_ref `#501` | 2,451 | **−546**(−2.204 pp) | 502 / 1,048 |
| R2 163 `graphcoord` | 2,550 | −645(−2.604 pp) | 462 / 1,107 |
| R2 123 `beh` | 2,566 | −661(−2.668 pp) | 447 / 1,108 |
| `base_rq` | 2,093 | −188(−0.759 pp) | 587 / 775 |
| v28 `#901` | 2,573 | −668 | 无存量 trace,仅总数 |
| `#579` | 2,610 | −705 | 无存量 trace,仅总数 |
| `#604` | 2,611 | −706 | 无存量 trace,仅总数 |

## Stage4 / R2

- Stage4:`verdict=PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T082555Z.json`)。
- R2:六件套上传 `r2:genrec/447/`(56 个文件),逐文件 SHA 见 `r2_ledger.json` 447 条目。

## 判定

- L1 守卫判 `COLLAPSE` → 不计入机制判定;v36 需先解决/修正稳定性判定。
- 即使忽略守卫,`1,905 ≤ 2,573`,也是负结果,不进入横向迁移。
- 流程缺陷:`completion_receipt.world_size=4` vs trainer `world_size=1`(D2,仅报告字段)。
