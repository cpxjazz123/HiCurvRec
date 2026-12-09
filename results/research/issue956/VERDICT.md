# Issue #956 VERDICT

**NEGATIVE**(零缺陷 + 守卫 OK)。

| 项 | 值 |
|---|---|
| v36 hits | **1,931** |
| R@10 | `0.0779509` |
| baseline_ref_single(k64) | `2,225` |
| S_single(k64) | `2,255` |
| 差 vs baseline_ref | **-294** |
| 差 vs S | **-324** |
| 守卫 | OK(`l1_norm=0.03125`,`L1_unique=248`) |
| Stage4 | PASS(`archive_ready=true, issues=[]`) |
| R2 | `r2:genrec/476/` |

按 Issue 判定:v36 < baseline_ref → **负结果,继续诊断**;不计为部分提升,不算达标。
单卡 `world_size=1` / micro-batch 1024 / grad accumulation 4 / global 4096,与四卡历史数字不可直接比较;
四卡 v23 `2,289` 与冻结 k=32 `2,092` 仅披露。
