@cpxjazz123 已完成固定版本 HypRQ-VAE 的正式 Stage2 + Stage3，并以 Stage4 审计收口。

- Stage2：`stage2_23ad83944b784c11a75762c631ab8017`，1000 epoch，单卡；SID `2bfd4e6a…`，checkpoint `0cf431c2…`。
- SID：三码碰撞率 `0.07488409594839751`，L3 refinement gain `1.0396 bits`；重载 `differing_items=0`、`tokens_match=true`。
- Stage3：`Dec-06-2026_18-32-09`，trainer SHA `a0780aa6…`，`world_size=1`、batch 4096、150 epoch、seed 42、beam 20。
- 结果：**test R@10 = 0.08202809623768771**，R@5 = `0.06709187792669143`，NDCG@10 = `0.06235214104723573`；超过当前 `0.065` 线。
- Stage4：单卡模式 **PASS**，`archive_ready=true`，0 issues；报告 `results/research/stage4/audits/audit_20261206T081307Z.json`。
  四卡/单卡已区分：四卡要求每卡 batch 1024，单卡要求 batch 4096；四卡对照 `TIGER_2018_graphwedge_geokernel_rq` 也 PASS（`audit_20261206T081357Z.json`）。
- 归档：`r2:genrec/388/`，六件套齐全（源码、SID、checkpoint、recall、decode_trace、decode_trace_table）；trace 行数 24,772，rank mismatch 0。

报告：`results/research/issue747/REPORT.md`。关闭本 Issue。
