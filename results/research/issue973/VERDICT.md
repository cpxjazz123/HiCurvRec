# Issue #973 VERDICT

**校准完成(PASS)**,同时修正 Issue 前提。

| 项 | 值 |
|---|---|
| `baseline_ref_single(base_rq)` | **2029** |
| `S_single(base_rq)` | **2059** |
| 范围 | 1662 / 1801 / 2029,span 367 |
| 历史 2,093 协议 | **单卡** micro 4096(归档 `train_start`),非四卡 |
| 守卫 / Stage4 / R2 | 三次 OK / PASS / `486` `487` `488` |

报告已标注 span 367 与 `+30` 余量的关系;历史 2,093 与最高复跑 2,029 的差(64)在运行方差内。
