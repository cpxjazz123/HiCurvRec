## #930 完成 — graphm4 K_geo v29 单卡 Stage2/3/4:负结果(1,940 hits;比 v28 m4 +116)

**Stage2(单卡,global 4096):** run `stage2_e8548adc6260425a90e731a8827f3bcf`,
`world_size=1`,micro-batch 1024,grad accum 4,1000 epochs,seed 42;日志
`accumulation_steps=4 global_batch=4096`。SID `ae5d20f5…`;碰撞
`0.974602 / 0.360411 / 0.044447`;L1 unique `252`;占用 `252/255/256`;
`l1_hard_er=13.824742`;entropy `7.586619 / 12.305480 / 13.175240`;caps
`1.287280/1.430920`;核权 `0.846633/1.0/1.156954/1.008172`,范围 `1.3665×`,`K<1=0.5`。

**容量守卫:** `L1_norm=0.015625 < 0.5`、`L1_unique=252 ≥ 128` → **OK**,
`counts_for_mechanism=true`。

**Stage3(单卡,150 epochs,beam 20,同轮 trace):**
`test_R@10=0.0783142` → **1,940 / 24,772**;R@5 `0.0656790`;`rank_mismatches=0`;
checkpoint sha `2f4f3d77…`;首失 L1/L2/L3/full `14,666/6,800/848/518`;
条件 `L2|L1=0.327132`、`L3|L2=0.743497`;零命中 `0.5920/0.8665/0.9008/0.9217`。
配对:vs v28 m4 **+116**(654 gained/538 lost)、vs baseline −366、vs v20 −432、
vs base_rq −153、vs R2 163 −610、vs R2 123 −626;`#663` 仅总数 −464。
SID 准入 `allow=true`(L3 0.0444、quant 0.0792、rank 7.75)。

**Stage4:** `verdict=PASS`,`archive_ready=true`,`issues=[]`。
**R2:** `r2:genrec/450/`(57 文件)。

**判定:** 守卫 OK;v29 比 v28 m4 高 +116(gain-adaptive caps 方向有效),但仍
`1,940 ≤ 2,372` → 按 Issue 规则记录**负结果/无提升**,下一步继续分析 m4 的核强度。
**缺陷:** D2 `completion_receipt.world_size=4` vs trainer `1`(仅报告字段)。
