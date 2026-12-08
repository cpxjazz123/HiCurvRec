## #934 graphm4 v31 单卡 Stage2/3/4 完成 — **1,925 hits(R@10 0.07771),负结果/无提升**

**结论:** `1,925 / 24,772`(R@10 `0.0777087`,`R@5 0.063943`),按 issue 判定线
`≤2,372` → **记录负结果/无提升**;守卫 **OK**,结果计入机制判定。

**Stage2(单卡 accum):** `world_size=1`,batch 1024 × accumulation 4 = **global 4096**,
1000 epochs,seed 42。SID sha `648d80c3…`;L1_unique `251/256`,L1_collision `0.97470`,
**l1_norm `0.01953` → OK**,L1 hard ER `0.983975`;L2/L3 unique `256/256`,
L2|L1 `0.00747`,L3|L2 `0.00410`,三码 collision `0.04062 < 0.4`。
核权:p=2.0,caps `1.082530/1.123795`,K `0.877411/1.0/1.132548/1.007110`,
范围 `1.290784×`,`K<1` 占 `50%`。

**Stage3(24,772 行):**
- 首失 L1/L2/L3/full-SID `14,596 / 6,869 / 855 / 527`;
- 条件 L2|L1 `0.324980`、L3|L2 `0.741458`;
- 零命中 L1/L2/L3/full `0.58921 / 0.86650 / 0.90102 / 0.92229`;`er 0.983975`。

| 对照 | hits | Δ | gained / lost |
|---|---|---|---|
| v29 #930 | 1,940 | **−15** | 608 / 623 |
| v28 #928 | 1,824 | **+101** | 666 / 565 |
| v20 #828 | 2,372 | −447 | 531 / 978 |
| baseline graphm4 | 2,306 | −381 | 548 / 929 |
| base_rq | 2,093 | −168 | 577 / 745 |
| #663 | 2,404 | −479 | —(无 trace) |
| R2 163 / R2 123 | 2,550 / 2,566 | −625 / −641 | 475/1,100;447/1,088 |

**Stage4:** **PASS**,`archive_ready=true`,`issues=[]`;**R2:`r2:genrec/453/`**。
checkpoint sha `a596942c…`。

**判定:** p=2.0 的 caps 减弱相对 v29 仅 −15、相对 v28 +101,远未恢复 v20;
核强度不是 m4 落后 v20 的主因,记录负结果,下一步继续分析 m4 的核强度/目标质量。
未改核心机制/`model/*.py`/核公式/图/`beh`;单卡口径与 global 4096 已在报告标明。

证据:`results/research/issue934/`(REPORT / VERDICT / STAGE2_METRICS / L1_GUARD /
STAGE3_ANALYSIS / STAGE4_AUDIT / R2_UPLOAD / DEFECTS / ACCUMULATION_DIFF / PROGRESS)。
