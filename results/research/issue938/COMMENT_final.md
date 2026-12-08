## #938 graphm4 v32 单卡 Stage2/3/4 完成 — **1,984 hits(R@10 0.08009),负结果:迁移复现失败**

**结论:** `1,984 / 24,772`(R@10 `0.0800904`,`R@5 0.067052`),按 issue 判定线
`< 2,372` → **负结果,需继续诊断**;守卫 **OK**,计入机制判定。
相对 v28/v29/v31 为 +160/+44/+59,但仍比 v20 低 388、比 baseline 低 322。

**Stage2(单卡 accum):** `world_size=1`,batch 1024 × accumulation 4 = **global 4096**,
1000 epochs,seed 42。SID sha `04c3b3ff…`;L1_unique `253/256`,L1_collision `0.97450`,
**l1_norm `0.01172` → OK**,L1 hard ER `0.984983`;prefix2 unique/collision `6,431/0.351844`,
triple `9,573/0.035174`(v20:`6,510/0.343882`、`9,561/0.036384`),full SID `9,922` unique。
核权:权重 `0/0.5/1.0`,K `0.890155/0.993614/1.110925/0.997690`,范围 `1.248012×`,
`K<1` `53.98%`(与 v20 逐位相同);target digest `b99f91be…`。

**Stage3(24,772 行):**
- 首失 L1/L2/L3/full-SID `14,646 / 6,839 / 785 / 518`;
- 条件 L2|L1 `0.324610`、L3|L2 `0.761180`;
- 零命中 L1/L2/L3/full `0.59123 / 0.86731 / 0.89900 / 0.91991`;`er 0.984983`。

| 对照 | hits | Δ | gained / lost |
|---|---|---|---|
| v20 #828 | 2,372 | **−388** | 578 / 966 |
| baseline graphm4 | 2,306 | −322 | 612 / 934 |
| #663 | 2,404 | −420 | —(无 trace) |
| base_rq | 2,093 | −109 | 615 / 724 |
| v31 #934 | 1,925 | **+59** | 657 / 598 |
| v29 #930 | 1,940 | +44 | 639 / 595 |
| v28 #928 | 1,824 | +160 | 694 / 534 |
| R2 163 / R2 123 | 2,550 / 2,566 | −566 / −582 | 523/1,089;492/1,074 |

**Stage4:** **PASS**,`archive_ready=true`,`issues=[]`;**R2:`r2:genrec/454/`**;
checkpoint sha `a9d73e55…`。

**关键发现:** 核统计与 v20 逐位相同、SID prefix 结构接近,Stage3 仍低 388。最可疑的是
`graphcoord.py` 代际:v20 使用带退化子空间规范化(`DEGENERATE_RTOL=0.01`)的版本,
当前复制源没有;目标 Procrustes `0.00435`,`mu` max `9.34e-5`。下一步应使用 v20 的
graphcoord 重建目标后再跑第二段。单卡 accum 与四卡 DDP 的 global 4096 组成差异已标注。

未改核心机制/`model/*.py`/核公式/图/`beh`。
证据:`results/research/issue938/`(REPORT / VERDICT / STAGE2_METRICS / L1_GUARD /
STAGE3_ANALYSIS / STAGE4_AUDIT / R2_UPLOAD / DEFECTS / ACCUMULATION_DIFF / PROGRESS)。
