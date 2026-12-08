## #954 graphrecip v35 单卡 Stage2/3/4 完成 — **1,822 hits(R@10 0.07355),NEGATIVE**

**结论:** `1,822 / 24,772`,`< 2,092 (baseline_ref_single)` → **负结果**;
相对单卡基线最高值 **−270**(R1 2,092)、对 R2 1,869 为 −47、对 R3 1,791 为 +31;
相对四卡 v23 2,289(披露)−467。

**Stage2(单卡 accum):** `world_size=1`,batch 1024 × accum 4 = **global 4096**,1000 epochs,
seed 42。SID sha `9f8b578e…`;L1_unique `246/256`,**l1_norm `0.03906` → OK**,L1 hard ER `0.987704`;
prefix2 collision `0.360109`,triple `0.042935`;核权 `0/0.5/1.0`,K
`0.626079/0.977054/1.596720/1.070624`,范围 `2.550348×`,`K<1` `52.21%`。target sha `213d8d59…`,
valid `2,052`,edges `7,156`。

**Stage3(24,772 行):**
- 首失 L1/L2/L3/full-SID `14,698 / 6,990 / 658 / 604`;
- 条件 L2|L1 `0.306135`、L3|L2 `0.786641`;
- 零命中 L1/L2/L3/full `0.59333 / 0.87550 / 0.90207 / 0.92645`;`er 0.987704`。

| 对照 | hits | Δ | gained / lost |
|---|---|---|---|
| 单卡基线 R1 | 2,092 | **−270** | 513 / 783 |
| 单卡基线 R2 | 1,869 | −47 | 579 / 626 |
| 单卡基线 R3 | 1,791 | +31 | 652 / 621 |
| v23(四卡,披露) | 2,289 | −467 | 471 / 938 |
| base_rq | 2,093 | −271 | 535 / 806 |
| R2 163 / R2 123 | 2,550 / 2,566 | −728 / −744 | 401/1,129;400/1,144 |

**Stage4:** **PASS**,`archive_ready=true`,`issues=[]`;**R2:`r2:genrec/472/`**(56 files);
checkpoint sha `e778fb5d…`。

**Lineage 说明:** v35 目标 vs v23 Procrustes `0.932412`(冻结 graphcoord k=32 vs v23 k=64
退化规范化);图监督坐标系与 v23 不同,不能排除部分差距来自目标 lineage。对单卡基线(同一冻结
graphcoord)比较公平,负结果成立。下一步应先解决/隔离目标坐标系差异,而非继续调核强度。

未改核心机制/`model/*.py`/核公式/图/`beh`;单卡口径与 global 4096 已标注。
证据:`results/research/issue954/`(REPORT / VERDICT / STAGE2_METRICS_R1 / L1_GUARD /
STAGE3_ANALYSIS / STAGE4_AUDIT / R2_UPLOAD / PROGRESS)。
