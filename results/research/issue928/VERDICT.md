# Issue #928 VERDICT — graphm4 K_geo v28 单卡完整运行

## 判定

**负结果/无提升(守卫 OK)。** 容量守卫 `L1_norm=0.02734`、`L1_unique=249` 判 **OK**,
计入机制判定;但 Stage3 `test_R@10=0.0736315` → **1,824 / 24,772**,
低于 v20 `2,372`、baseline `2,306`、`#663` `2,404`,也低于 `base_rq` `2,093`。
按 Issue 规则:`≤2,372` → 记录负结果/无提升,下一步分析 graphm4 的 v28 迁移问题。

| 验收 | 结果 |
|---|---|
| Stage2 单卡 global 4096 | PASS(`accum=4`,`global_batch=4096`) |
| SID 指标 | PASS(SID、三层碰撞、L1_unique、占用、P/N/C、er、entropy、核权) |
| 容量守卫 | PASS:`L1_norm=0.02734`,`L1_unique=249` → OK |
| SID 准入 | PASS(`allow=true`;L3 0.0428、quant 0.0786、rank 7.95) |
| Stage3 单卡 | PASS(150 epochs、beam 20、`rank_mismatches=0`) |
| Stage4 | PASS:`archive_ready=true`,`issues=[]` |
| R2 | PASS:`r2:genrec/448/`(58 文件) |
| 报告 | PASS:配对差/互换/首失/条件/零命中/核权/守卫齐全 |
| 禁止项 | PASS:未改核心机制;无双核/模体分支/#604/beh;未重复运行 |
| 缺陷 | D2 receipt `world_size=4` vs trainer `1`(仅报告字段) |

## 关键事实

- Stage2 SID `4a9fe8ba…`;碰撞 `0.974904 / 0.357085 / 0.042834`;占用 `249/255/256`;
  `l1_hard_er=15.295284`;核权范围 `1.579×`,`K<1=0.5`,`negative_mass=0`。
- Stage3 首失 `15,064 / 6,706 / 701 / 477`;条件 `0.309230 / 0.766489`;
  零命中 `0.608106 / 0.878815 / 0.907113 / 0.926368`。
- 配对差:vs baseline −482(489 gained/971 lost);vs v20 −548(474/1022);
  vs base_rq −269;vs R2 163 −726;vs R2 123 −742;`#663` 无 trace,仅总数 −580。
