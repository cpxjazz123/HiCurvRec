# Issue #938 VERDICT — graphm4 K_geo v32 第二段

## 判定:**NEGATIVE(迁移复现失败)**,流程零缺陷

`test_R@10 = 0.0800904`,**1,984 / 24,772 hits**,`BELOW_V20`。
守卫 **OK**(L1_norm `0.01172`,L1_unique `253`),结果计入机制判定。

| 对照 | hits | 差 |
|---|---|---|
| #663 | 2,404 | −420 |
| v20 #828 | 2,372 | −388 |
| baseline graphm4 | 2,306 | −322 |
| base_rq | 2,093 | −109 |
| v31 #934 | 1,925 | +59 |
| v29 #930 | 1,940 | +44 |
| v28 #928 | 1,824 | +160 |
| R2 163 / R2 123 | 2,550 / 2,566 | −566 / −582 |

## 验收

| # | 要求 | 结果 |
|---|---|---|
| C1 | Stage2 单卡 global 4096,1000 epochs | PASS(accum 4) |
| C2 | SID + 分层指标齐全 | PASS(`STAGE2_METRICS.json`) |
| C3 | 容量守卫 | **OK**(`L1_GUARD.json`) |
| C4 | SID 准入 | collision `0.03507 < 0.4`,allow |
| C5 | Stage3 单卡 150 epochs,trace 同轮 | PASS |
| C6 | Stage4 | **PASS**,`archive_ready=true`,`issues=[]` |
| C7 | R2 六件套 | **`r2:genrec/454/`** |
| C8 | 报告全部口径 | PASS(本文件 + `STAGE3_ANALYSIS.json`) |
| C9 | 禁止项(核心机制/双核/模体/#604/beh/重复) | 未触碰 |

## 关键发现

核形状与 v20 逐位相同、SID prefix 结构接近,但 Stage3 仍低 388:
说明核形状不是唯一缺口。最可疑的是 `graphcoord.py` 代际差异——v20 使用带退化子空间规范化
(`DEGENERATE_RTOL=0.01`)的版本,当前复制源没有;目标 Procrustes `0.00435`,`mu` max `9.34e-5`。
下一步应使用 v20 的 graphcoord 重建目标后再跑第二段。
