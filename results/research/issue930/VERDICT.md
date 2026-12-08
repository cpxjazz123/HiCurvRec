# Issue #930 VERDICT — graphm4 K_geo v29 单卡完整运行

## 判定

**负结果/无提升(守卫 OK)。** 容量守卫 `L1_norm=0.015625`、`L1_unique=252` 判 **OK**,
计入机制判定;Stage3 `test_R@10=0.0783142` → **1,940 / 24,772**。
v29 比 v28 m4 `1,824` 高 **+116**(gain-adaptive caps 方向有效),但仍低于
v20 `2,372`、baseline `2,306`、`#663` `2,404` 与 `base_rq` `2,093`。
按 Issue 规则:`≤2,372` → 记录负结果/无提升,下一步继续分析 m4 的核强度。

| 验收 | 结果 |
|---|---|
| Stage2 单卡 global 4096 | PASS(`accum=4`,`global_batch=4096`) |
| SID 指标 | PASS(三层碰撞、L1_unique、占用、P/N/C、er、entropy、核权、caps) |
| 容量守卫 | PASS:`L1_norm=0.015625`,`L1_unique=252` → OK |
| SID 准入 | PASS(`allow=true`;L3 0.0444、quant 0.0792、rank 7.75) |
| Stage3 单卡 | PASS(150 epochs、beam 20、`rank_mismatches=0`) |
| Stage4 | PASS:`archive_ready=true`,`issues=[]` |
| R2 | PASS:`r2:genrec/450/`(57 文件) |
| 报告 | PASS:配对差/互换/首失/条件/零命中/核权/守卫齐全 |
| 禁止项 | PASS |
| 缺陷 | D2 receipt `world_size=4` vs trainer `1`(仅报告字段) |

## 关键事实

- Stage2 SID `ae5d20f5…`;碰撞 `0.974602 / 0.360411 / 0.044447`;占用 `252/255/256`;
  `l1_hard_er=13.824742`;caps `1.287280/1.430920`;核权范围 `1.3665×`。
- Stage3 首失 `14,666 / 6,800 / 848 / 518`;条件 `0.327132 / 0.743497`;
  零命中 `0.592039 / 0.866543 / 0.900775 / 0.921686`。
- 配对差:vs v28 m4 **+116**(654 gained/538 lost);vs baseline −366(557/923);
  vs v20 −432(538/970);vs base_rq −153;vs R2 163 −610;vs R2 123 −626;
  `#663` 无 trace,仅总数 −464。
