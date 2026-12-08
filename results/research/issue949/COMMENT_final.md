## #949 graphm3 v33 单卡 Stage2/3/4 完成 — **1,888 hits(R@10 0.07622),PARTIAL**

**结论:** `1,888 / 24,772`,`1,872 ≤ 1,888 < 1,902` → **高于单卡基线最高值(1,872,+16),
但未过 S_single(1,902,−14)**,记录为部分提升。

**Stage2(单卡 accum):** `world_size=1`,batch 1024 × accum 4 = **global 4096**,1000 epochs,
seed 42。SID sha `ba4b9c60…`;L1_unique `239/256`,L1_collision `0.975912`,**l1_norm `0.06641` → OK**,
L1 hard ER `0.978129`;prefix2 collision `0.429651`,triple `0.073272`;核权 `2.0/0.5/0.2`,
K `0.697489/0.990926/1.165267/0.981180`,范围 `1.670659×`,`K<1` `52.39%`。target sha `3aab7c28…`。

**Stage3(24,772 行):**
- 首失 L1/L2/L3/full-SID `14,163 / 7,348 / 691 / 682`;
- 条件 L2|L1 `0.307381`、L3|L2 `0.788102`;
- 零命中 L1/L2/L3/full `0.57173 / 0.86836 / 0.89625 / 0.92378`;`er 0.978129`。

| 对照 | hits | Δ | gained / lost |
|---|---|---|---|
| 单卡基线 R1 | 1,872 | **+16** | 641 / 625 |
| 单卡基线 R2 | 1,847 | +41 | 657 / 616 |
| 单卡基线 R3 | 1,687 | +201 | 737 / 536 |
| v23(四卡,披露) | 2,414 | −526 | 442 / 968 |
| base_rq | 2,093 | −205 | 572 / 777 |
| R2 163 / R2 123 | 2,550 / 2,566 | −662 / −678 | 435/1,097;441/1,119 |

**Stage4:** **PASS**,`archive_ready=true`,`issues=[]`;**R2:`r2:genrec/467/`**(58 files);
checkpoint sha `55b0d986…`。

**判定:** v33 高于全部单卡基线画次,但差 `S_single` 14 hits;首失 L2 `7,348` 与条件 L2|L1
`0.3074` 是主要缺口。下一轮应针对 L2 条件存活分析,而非继续加大核强度。

未改核心机制/`model/*.py`/核公式/图/`beh`;单卡口径与 global 4096 已标注。
证据:`results/research/issue949/`(REPORT / VERDICT / STAGE2_METRICS_R1 / L1_GUARD /
STAGE3_ANALYSIS / STAGE4_AUDIT / R2_UPLOAD / ACCUMULATION_DIFF / PROGRESS)。
