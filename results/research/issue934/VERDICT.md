# Issue #934 VERDICT — graphm4 K_geo v31 第二段

## 判定:**NEGATIVE(无提升)**,流程零缺陷

`test_R@10 = 0.0777087`,**1,925 / 24,772 hits**。按 issue 判定线:
`1,925 ≤ 2,372` → 记录负结果/无提升。守卫 **OK**(L1_norm `0.019531`,L1_unique `251`),
结果计入机制判定,不是稳定性失败。

| 对照 | hits | 差 |
|---|---|---|
| #663(graphm4 最好) | 2,404 | −479 |
| v20 #828 | 2,372 | −447 |
| baseline graphm4 | 2,306 | −381 |
| base_rq | 2,093 | −168 |
| v29 #930 | 1,940 | −15 |
| v28 #928 | 1,824 | +101 |
| R2 163 / R2 123 | 2,550 / 2,566 | −625 / −641 |

## 验收

| # | 要求 | 结果 |
|---|---|---|
| C1 | Stage2 单卡 global 4096,1000 epochs | PASS(accum 4) |
| C2 | SID + 分层指标齐全 | PASS(`STAGE2_METRICS.json`) |
| C3 | 容量守卫 | **OK**(`L1_GUARD.json`) |
| C4 | SID 准入 | collision `0.0405 < 0.4`,allow |
| C5 | Stage3 单卡 150 epochs,trace 同轮 | PASS |
| C6 | Stage4 | **PASS**,`archive_ready=true`,`issues=[]` |
| C7 | R2 六件套 | **`r2:genrec/453/`** |
| C8 | 报告全部口径 | PASS(本文件 + `STAGE3_ANALYSIS.json`) |
| C9 | 禁止项(核心机制/双核/模体/#604/beh/重复) | 未触碰 |

## 缺陷与修复(不计入机制)

1. §63 分层记录未自动生成 → 手工写入 `stage2_metrics/<sid>.json`;首轮 Stage4 因此 INCOMPLETE。
2. 树缺 `target_identity.json` → Stage4 按 legacy 目标 FAIL;补 sidecar 后 PASS。
3. trace merge 在 test_final 后约 1.5 min 完成,产物有效。
